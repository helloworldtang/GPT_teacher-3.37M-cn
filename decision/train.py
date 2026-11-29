"""训练主流程：合成数据 → 编码 → AdamW + warmup/cosine → 验证集早停 → checkpoint。

用法：uv run python -m decision.train --config decision/config.yml
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812  # torch 惯例短名
import yaml
from torch import Tensor

from core.tokenizer import load_tokenizer
from core.utils import ensure_dir, num_threads, set_seed
from decision import data as ddata
from decision.checkpoint import save_checkpoint
from decision.model import DecisionModel


def load_config(path: str) -> dict[str, Any]:
    """加载 YAML 配置文件。

    Args:
        path: 配置路径。

    Returns:
        配置字典。
    """
    with open(path, encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)
    return cfg


def get_device(want: str | None = None) -> torch.device:
    """解析训练设备（优先级 CUDA > MPS > CPU）。

    Args:
        want: "auto"/"cpu"/"cuda"/"mps"，None 等同 auto。

    Returns:
        目标设备。

    Raises:
        RuntimeError: 指定了不可用设备或未知选项。
    """
    if want is None or want == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if want == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 cuda 但不可用")
    if want == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError("指定了 mps 但不可用")
    return torch.device(want)


def ranked_probability_loss(logits: Tensor, labels: Tensor) -> Tensor:
    """有序档位的 ranked probability score 损失（score 原语用）。

    RPS = Σ_i (Σ_{j<=i} p_j − Σ_{j<=i} y_j)²，档位有序时比 CE 多教"相邻档更接近"。

    Args:
        logits: 未施温 logits，[B, K]，K 为档位数。
        labels: 档位下标，[B]。

    Returns:
        标量损失。
    """
    probs: Tensor = F.softmax(logits, dim=-1)
    cum_p: Tensor = torch.cumsum(probs, dim=-1)  # [B, K]
    k = logits.shape[-1]
    idx = torch.arange(k, device=logits.device)
    cum_y: Tensor = (idx.unsqueeze(0) >= labels.unsqueeze(1)).to(probs.dtype)  # [B, K]
    rps: Tensor = ((cum_p - cum_y) ** 2).sum(dim=-1).mean()
    return rps


def collate(
    rows_enc: list[ddata.RowEncoding],
    pad_id: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """把同 K 的已编码行装成一个 batch（pad + 掩码 + 位置张量）。

    Args:
        rows_enc: 同 batch 内选项数必须一致的已编码行。
        pad_id: 填充 token id（分词器无 pad 时用 eos）。
        device: 目标设备。

    Returns:
        (idx [B,T] int64, opt_pos [B,K] int64, decide_pos [B] int64,
         key_mask [B,T] bool, labels [B] int64, qtype_is_score [B] bool)。
    """
    max_len = max(len(r.ids) for r in rows_enc)
    b = len(rows_enc)
    k = len(rows_enc[0].opt_ends)
    idx = torch.full((b, max_len), pad_id, dtype=torch.long)
    key_mask = torch.zeros((b, max_len), dtype=torch.bool)
    opt_pos = torch.zeros((b, k), dtype=torch.long)
    decide_pos = torch.zeros((b,), dtype=torch.long)
    labels = torch.zeros((b,), dtype=torch.long)
    qtype_is_score = torch.zeros((b,), dtype=torch.bool)
    for i, r in enumerate(rows_enc):
        n = len(r.ids)
        idx[i, :n] = torch.tensor(r.ids, dtype=torch.long)
        key_mask[i, :n] = True
        opt_pos[i] = torch.tensor(r.opt_ends, dtype=torch.long)
        decide_pos[i] = r.decide_pos
        labels[i] = r.label
        qtype_is_score[i] = r.qtype == "score"
    return (
        idx.to(device),
        opt_pos.to(device),
        decide_pos.to(device),
        key_mask.to(device),
        labels.to(device),
        qtype_is_score.to(device),
    )


@torch.no_grad()
def evaluate_acc(
    model: DecisionModel,
    rows_enc: list[ddata.RowEncoding],
    pad_id: int,
    device: torch.device,
    batch_size: int,
) -> float:
    """在已编码行上算 top-1 准确率（温度不影响 argmax）。

    Args:
        model: 决策模型。
        rows_enc: 已编码行。
        pad_id: 填充 id。
        device: 设备。
        batch_size: batch 大小。

    Returns:
        top-1 准确率。
    """
    model.eval()
    correct = 0
    total = 0
    for batch in ddata.iter_batches(rows_enc, batch_size, shuffle=False):
        idx, opt_pos, decide_pos, key_mask, labels, _ = collate(batch, pad_id, device)
        logits = model(idx, opt_pos, decide_pos, key_mask)
        pred = logits.argmax(dim=-1)
        correct += int((pred == labels).sum().item())
        total += int(labels.numel())
    model.train()
    return correct / total if total else 0.0


def main() -> None:
    """训练入口：配置校验 → 数据构建 → 训练循环 → 保存最优 checkpoint。"""
    parser = argparse.ArgumentParser(description="训练 decision 模块的三原语决策模型")
    parser.add_argument("--config", default="decision/config.yml", help="配置文件路径")
    parser.add_argument("--device", default=None, help="cpu/cuda/mps，默认自动")
    args = parser.parse_args()

    cfg = load_config(args.config)
    assert cfg["label_spaces"] == ddata.LABEL_SPACES, "config.yml 的 label_spaces 与 data.LABEL_SPACES 不一致"
    assert int(cfg["data"]["seed"]) == int(cfg["training"]["seed"]), "data.seed 与 training.seed 必须一致"

    set_seed(int(cfg["training"]["seed"]))
    torch.set_num_threads(num_threads())
    device = get_device(args.device)

    import os

    tok_path = str(cfg["tokenizer"]["path"])
    if str(cfg["tokenizer"]["type"]) == "hf_tokenizers":
        # load_tokenizer 对缺失文件会静默回退 ByteTokenizer——训练用错分词器不报错但全盘皆错，必须显式拦截。
        assert os.path.exists(tok_path), f"分词器文件缺失: {tok_path}（可 cp train/tokenizer.json 到该路径）"
    tok = load_tokenizer(str(cfg["tokenizer"]["type"]), str(cfg["tokenizer"]["path"]))
    pad_id = tok.pad_id if tok.pad_id is not None else (tok.eos_id if tok.eos_id is not None else 0)
    max_len = int(cfg["model"]["seq_len"])

    # 数据：jsonl 不存在则构建落盘（落盘是为了 md5 指纹可审计）。
    paths = {s: str(cfg["data"][f"{s}_path"]) for s in ("train", "val", "cal", "test")}
    missing = [p for p in paths.values() if not Path(p).exists()]
    if missing:
        train_r, val_r, cal_r, test_r = ddata.make_splits(cfg)
        for name, recs in (("train", train_r), ("val", val_r), ("cal", cal_r), ("test", test_r)):
            ddata.save_jsonl(recs, paths[name])
        print(f"已生成数据切分: {list(paths.values())}（test 为独立测试，只读一次）")
    splits_enc = {
        s: [ddata.encode_row(r, tok, max_len) for r in ddata.explode_records(ddata.load_jsonl(p))]
        for s, p in paths.items()
    }
    print("行数: " + " / ".join(f"{s}={len(rows)}" for s, rows in splits_enc.items()) + f" | 设备: {device}")

    model_cfg = cfg["model"]
    model = DecisionModel(
        vocab_size=tok.vocab_size,
        n_layer=int(model_cfg["n_layer"]),
        n_head=int(model_cfg["n_head"]),
        n_embd=int(model_cfg["n_embd"]),
        seq_len=int(model_cfg["seq_len"]),
        dropout=float(model_cfg["dropout"]),
        head_dim=int(model_cfg["head_dim"]),
    ).to(device)
    print(f"分词器词表: {tok.vocab_size} | 可训练参数: {model.num_params():,}")

    train_rows = splits_enc["train"]
    val_rows = splits_enc["val"]
    batch_size = int(cfg["training"]["batch_size"])
    ord_weight = float(cfg["training"]["ord_weight"])
    opt = torch.optim.AdamW(  # type: ignore[attr-defined]  # torch 2.4 stubs 未导出，仓内先例同此写法
        model.parameters(), lr=float(cfg["training"]["lr"]), weight_decay=float(cfg["training"]["weight_decay"])
    )
    total_steps = int(cfg["training"]["epochs"]) * math.ceil(len(train_rows) / batch_size)
    warmup = int(cfg["training"]["warmup_steps"])

    def lr_at(step: int) -> float:
        """warmup + cosine 衰减的学习率。"""
        if step < warmup:
            return float(cfg["training"]["lr"]) * step / max(1, warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return float(cfg["training"]["lr"]) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    best_acc = 0.0
    best_step = -1
    patience = int(cfg["training"]["early_stopping_patience"])
    stale_evals = 0
    step = 0
    t0 = time.time()
    model.train()
    for epoch in range(int(cfg["training"]["epochs"])):
        for batch in ddata.iter_batches(
            train_rows, batch_size, shuffle=True, seed=int(cfg["training"]["seed"]) + epoch
        ):
            step += 1
            lr = lr_at(step)
            for group in opt.param_groups:
                group["lr"] = lr
            idx, opt_pos, decide_pos, key_mask, labels, qtype_is_score = collate(batch, pad_id, device)
            logits = model(idx, opt_pos, decide_pos, key_mask)
            loss = F.cross_entropy(logits, labels)
            if ord_weight > 0 and bool(qtype_is_score.any()):
                score_mask = qtype_is_score
                loss = loss + ord_weight * ranked_probability_loss(logits[score_mask], labels[score_mask])
            opt.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]  # torch 2.4 Tensor.backward 源码无注解
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step % int(cfg["training"]["eval_interval"]) == 0:
                acc = evaluate_acc(model, val_rows, pad_id, device, batch_size)
                mark = ""
                if acc > best_acc:
                    best_acc = acc
                    best_step = step
                    stale_evals = 0
                    save_checkpoint(str(Path(cfg["training"]["save_dir"]) / "best.pt"), model, cfg)
                    mark = " *"
                else:
                    stale_evals += 1
                print(
                    f"epoch {epoch + 1} step {step} | loss {float(loss.item()):.4f} | lr {lr:.5f}"
                    f" | val acc {acc:.4f}{mark}"
                )
                if stale_evals >= patience:
                    print(f"早停：连续 {patience} 次评估无提升（最优 val acc {best_acc:.4f} @ step {best_step}）")
                    print(f"训练耗时 {time.time() - t0:.0f}s")
                    return
    print(f"训练完成 | 最优 val acc {best_acc:.4f} @ step {best_step} | 耗时 {time.time() - t0:.0f}s")
    ensure_dir(str(Path(cfg["training"]["save_dir"])))
    with open(Path(cfg["training"]["save_dir"]) / "train_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"best_val_acc": best_acc, "best_step": best_step, "steps": step}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
