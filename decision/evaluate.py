"""独立测试评测：只读 test 切分，报告最终指标。

纪律：test 不参与早停与温度拟合；本命令是 test 的唯一读取入口，
用于校准的 validation 上的指标不是独立测试结果（Chinese-Jev/kev 同款纪律）。
用法：uv run python -m decision.evaluate --config decision/config.yml
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from core.tokenizer import load_tokenizer
from core.utils import set_seed
from decision import data as ddata
from decision.calibrate import ece_pooled, nll_parts
from decision.checkpoint import load_checkpoint
from decision.train import collate, get_device


@torch.no_grad()
def collect_logits(
    model: Any,
    rows_enc: list[ddata.RowEncoding],
    pad_id: int,
    device: torch.device,
    batch_size: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """收集测试行的未施温 logits 与标签（按选项数 K 分组）。

    Args:
        model: DecisionModel。
        rows_enc: 已编码行。
        pad_id: 填充 id。
        device: 设备。
        batch_size: batch 大小。

    Returns:
        [(logits [N_k, K], labels [N_k])]。
    """
    was_training = model.training
    model.eval()
    saved_t = model.temperature
    model.temperature = 1.0
    parts: list[tuple[torch.Tensor, torch.Tensor]] = []
    for batch in ddata.iter_batches(rows_enc, batch_size, shuffle=False):
        idx, opt_pos, decide_pos, key_mask, labels, _ = collate(batch, pad_id, device)
        parts.append((model(idx, opt_pos, decide_pos, key_mask).cpu(), labels.cpu()))
    model.temperature = saved_t
    if was_training:
        model.train()
    return parts


def main() -> None:
    """评测入口：test 切片一次性读数，报告总体与分原语指标。"""
    parser = argparse.ArgumentParser(description="独立测试评测（test 只读一次）")
    parser.add_argument("--config", default="decision/config.yml", help="配置文件路径")
    parser.add_argument("--checkpoint", default="decision/checkpoints/best.pt", help="checkpoint 路径")
    parser.add_argument("--device", default=None, help="cpu/cuda/mps，默认自动")
    args = parser.parse_args()

    set_seed(42)
    device = get_device(args.device)
    cfg, model = load_checkpoint(args.checkpoint, device)
    tok = load_tokenizer(str(cfg["tokenizer"]["type"]), str(cfg["tokenizer"]["path"]))
    pad_id = tok.pad_id if tok.pad_id is not None else (tok.eos_id if tok.eos_id is not None else 0)
    rows = ddata.explode_records(ddata.load_jsonl(str(cfg["data"]["test_path"])))
    rows_enc = [ddata.encode_row(r, tok, int(cfg["model"]["seq_len"])) for r in rows]

    parts = collect_logits(model, rows_enc, pad_id, device, int(cfg["training"]["batch_size"]))
    temperature = model.temperature
    nll = nll_parts(parts, temperature)
    ece = ece_pooled(parts, temperature)
    n = sum(int(lb.numel()) for _, lb in parts)
    n_correct = sum(int((lg.argmax(-1) == lb).sum().item()) for lg, lb in parts)

    by_type: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    idx0 = 0
    for lg, lb in parts:
        pred = lg.argmax(-1)
        for j in range(lb.numel()):
            qtype = rows_enc[idx0 + j].qtype
            by_type[qtype][0] += int(pred[j].item() == lb[j].item())
            by_type[qtype][1] += 1
        idx0 += int(lb.numel())

    report: dict[str, Any] = {
        "n_rows": n,
        "accuracy": n_correct / n,
        "nll": nll,
        "ece": ece,
        "temperature": temperature,
        "by_qtype": {k: {"acc": v[0] / v[1], "n": v[1]} for k, v in sorted(by_type.items())},
        "note": "test 独立测试切分；本命令是 test 的唯一读取入口",
    }
    out = Path("decision/docs")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "test_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    line = " | ".join(f"{k} {v['acc']:.1%}(n={v['n']})" for k, v in report["by_qtype"].items())
    print(f"test n={n} | 总体 acc {report['accuracy']:.1%} | NLL {nll:.4f} | ECE {ece:.4f} | T={temperature:.3f}")
    print(f"分原语: {line}")
    print(f"报告已写出: {out / 'test_report.json'}")


if __name__ == "__main__":
    main()
