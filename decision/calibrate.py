"""校准：温度拟合 + ECE 可靠性图 + 指针打分可视化。

温度在 cal 切片上按网格最小化 NLL 拟合，写回 checkpoint（model.temperature 唯一落点）。
用法：uv run python -m decision.calibrate --config decision/config.yml
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812  # torch 惯例短名
from torch import Tensor

from core.tokenizer import load_tokenizer
from core.utils import set_seed
from decision import data as ddata
from decision.checkpoint import load_checkpoint, save_checkpoint
from decision.train import collate, get_device


def nll(logits: Tensor, labels: Tensor, temperature: float = 1.0) -> float:
    """平均负对数似然（logits 先除以温度）。

    Args:
        logits: 未施温 logits，[N, K]。
        labels: 正确选项下标，[N]。
        temperature: 温度。

    Returns:
        平均 NLL。
    """
    logp: Tensor = F.log_softmax(logits / temperature, dim=-1)
    return float(-logp[torch.arange(len(labels)), labels].mean().item())


def ece(logits: Tensor, labels: Tensor, temperature: float = 1.0, n_bins: int = 10) -> float:
    """期望校准误差：按 top-1 置信度等宽分桶，Σ (桶占比 × |桶内真实准确率 − 桶内平均置信度|)。

    Args:
        logits: 未施温 logits，[N, K]。
        labels: 正确选项下标，[N]。
        temperature: 温度。
        n_bins: 分桶数。

    Returns:
        ECE（0=完美校准）。
    """
    probs: Tensor = F.softmax(logits / temperature, dim=-1)
    conf, pred = probs.max(dim=-1)
    correct = (pred == labels).to(probs.dtype)
    n = float(labels.numel())
    total = 0.0
    edges = torch.linspace(0.0, 1.0, n_bins + 1, device=logits.device)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        size = float(in_bin.sum().item())
        if size == 0:
            continue
        total += size / n * abs(float(correct[in_bin].mean().item()) - float(conf[in_bin].mean().item()))
    return total


def nll_parts(parts: list[tuple[Tensor, Tensor]], temperature: float) -> float:
    """分组 logits 的加权平均 NLL（不同 K 的组不能拼接，逐组计算后按行数加权）。

    Args:
        parts: [(logits [N_k, K], labels [N_k])]，各组 K 可不同。
        temperature: 温度。

    Returns:
        全体行的平均 NLL。
    """
    total = 0.0
    n = 0
    for lg, lb in parts:
        total += nll(lg, lb, temperature) * float(lb.numel())
        n += int(lb.numel())
    return total / n if n else float("inf")


def ece_pooled(parts: list[tuple[Tensor, Tensor]], temperature: float, n_bins: int = 10) -> float:
    """跨组池化置信度与正确性后计算 ECE（不同 K 的组不能拼 logits，但能拼 1-D 统计量）。

    Args:
        parts: [(logits, labels)]，各组 K 可不同。
        temperature: 温度。
        n_bins: 分桶数。

    Returns:
        ECE。
    """
    conf_list: list[Tensor] = []
    cor_list: list[Tensor] = []
    for lg, lb in parts:
        probs: Tensor = F.softmax(lg / temperature, dim=-1)
        conf, pred = probs.max(dim=-1)
        conf_list.append(conf)
        cor_list.append((pred == lb).to(probs.dtype))
    return ece_from_conf(torch.cat(conf_list), torch.cat(cor_list), n_bins)


def ece_from_conf(conf: Tensor, correct: Tensor, n_bins: int = 10) -> float:
    """由 (置信度, 正确性) 两个 1-D 张量计算 ECE。

    Args:
        conf: top-1 置信度，[N]。
        correct: 正确性 0/1，[N]。
        n_bins: 分桶数。

    Returns:
        ECE。
    """
    n = float(conf.numel())
    total = 0.0
    edges = torch.linspace(0.0, 1.0, n_bins + 1, device=conf.device)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        size = float(in_bin.sum().item())
        if size == 0:
            continue
        total += size / n * abs(float(correct[in_bin].mean().item()) - float(conf[in_bin].mean().item()))
    return total


def fit_temperature(
    parts: list[tuple[Tensor, Tensor]], t_min: float, t_max: float, t_points: int
) -> tuple[float, float]:
    """在对数均匀网格上搜最小化 NLL 的温度。

    Args:
        parts: [(logits, labels)]，各组 K 可不同。
        t_min: 网格下界。
        t_max: 网格上界。
        t_points: 网格点数。

    Returns:
        (最优温度, 对应 NLL)。
    """
    grid = torch.logspace(math.log10(t_min), math.log10(t_max), t_points)
    best_t = 1.0
    best_nll = float("inf")
    for t in grid.tolist():
        cur = nll_parts(parts, t)
        if cur < best_nll:
            best_nll = cur
            best_t = t
    return best_t, best_nll


@torch.no_grad()
def collect_logits(
    model: Any,
    rows_enc: list[ddata.RowEncoding],
    pad_id: int,
    device: torch.device,
    batch_size: int,
) -> list[tuple[Tensor, Tensor]]:
    """收集一批行的未施温 logits 与标签（model.eval 态，温度置 1）。

    Args:
        model: DecisionModel。
        rows_enc: 已编码行。
        pad_id: 填充 id。
        device: 设备。
        batch_size: batch 大小。

    Returns:
        [(logits [N_k, K], labels [N_k])]，按选项数 K 分组（不同 K 无法拼接）。
    """
    was_training = model.training
    model.eval()
    saved_t = model.temperature
    model.temperature = 1.0
    all_logits: list[Tensor] = []
    all_labels: list[Tensor] = []
    for batch in ddata.iter_batches(rows_enc, batch_size, shuffle=False):
        idx, opt_pos, decide_pos, key_mask, labels, _ = collate(batch, pad_id, device)
        all_logits.append(model(idx, opt_pos, decide_pos, key_mask).cpu())
        all_labels.append(labels.cpu())
    model.temperature = saved_t
    if was_training:
        model.train()
    return list(zip(all_logits, all_labels, strict=True))


def plot_reliability(parts: list[tuple[Tensor, Tensor]], temperature: float, out_path: str, n_bins: int = 10) -> None:
    """画校准前后可靠性图（对角线=完美校准）。

    Args:
        parts: [(logits, labels)]，各组 K 可不同。
        temperature: 拟合出的温度。
        out_path: 输出 png 路径。
        n_bins: 分桶数。
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "Heiti TC"]
    plt.rcParams["axes.unicode_minus"] = False

    edges = torch.linspace(0.0, 1.0, n_bins + 1)
    fig, ax = plt.subplots(figsize=(6, 6))
    for name, t, color in [("校准前 (T=1)", 1.0, "#888888"), (f"校准后 (T={temperature:.2f})", temperature, "#0a7cff")]:
        conf_list: list[Tensor] = []
        cor_list: list[Tensor] = []
        for lg, lb in parts:
            probs: Tensor = F.softmax(lg / t, dim=-1)
            conf, pred = probs.max(dim=-1)
            conf_list.append(conf)
            cor_list.append((pred == lb).to(probs.dtype))
        conf = torch.cat(conf_list)
        correct = torch.cat(cor_list)
        xs: list[float] = []
        ys: list[float] = []
        for i in range(n_bins):
            lo, hi = float(edges[i]), float(edges[i + 1])
            in_bin = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
            size = float(in_bin.sum().item())
            if size == 0:
                continue
            xs.append(float(conf[in_bin].mean().item()))
            ys.append(float(correct[in_bin].mean().item()))
        ax.plot(xs, ys, marker="o", label=name, color=color)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#cccccc", label="完美校准")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("模型置信度（top-1 概率）")
    ax.set_ylabel("真实准确率")
    ax.set_title("decision 模块可靠性图（cal 切片）")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_pointer_scores(
    model: Any,
    rows_enc: list[ddata.RowEncoding],
    pad_id: int,
    device: torch.device,
    out_path: str,
    per_type: int = 1,
) -> None:
    """每个原语挑一条样例，画各选项概率条形图（正确项高亮）。

    Args:
        model: DecisionModel（已施温）。
        rows_enc: 已编码行（cal 切片）。
        pad_id: 填充 id。
        device: 设备。
        out_path: 输出 png 路径。
        per_type: 每个原语挑几条。
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "Heiti TC"]
    plt.rcParams["axes.unicode_minus"] = False

    seen: dict[str, int] = {}
    picked: list[tuple[str, ddata.RowEncoding, Tensor]] = []
    for batch in ddata.iter_batches(rows_enc, 8, shuffle=False):
        idx, opt_pos, decide_pos, key_mask, labels, _ = collate(batch, pad_id, device)
        probs: Tensor = F.softmax(model(idx, opt_pos, decide_pos, key_mask), dim=-1).cpu()
        for j, r in enumerate(batch):
            if seen.get(r.qtype, 0) >= per_type:
                continue
            seen[r.qtype] = seen.get(r.qtype, 0) + 1
            picked.append((r.qtype, r, probs[j]))
        if len(picked) >= per_type * 3:
            break

    fig, axes = plt.subplots(1, len(picked), figsize=(5 * len(picked), 4))
    if len(picked) == 1:
        axes = [axes]
    names = {"noul": "noul（是/否）", "choice": "choice（多选）", "score": "score（定级）"}
    for ax, (qtype, r, p) in zip(axes, picked, strict=True):
        colors = ["#0a7cff" if i == r.label else "#bbbbbb" for i in range(len(p))]
        ax.barh(range(len(p)), p.tolist(), color=colors)
        ax.set_yticks(range(len(p)))
        ax.set_yticklabels([f"选项{i}" for i in range(len(p))])
        ax.set_xlim(0, 1)
        ax.set_title(f"{names.get(qtype, qtype)}｜正确：选项{r.label}")
        ax.invert_yaxis()
    fig.suptitle("指针头读出的选项概率（蓝=正确项）")
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    """校准入口：加载 best.pt → cal 切片拟温 → 写回 checkpoint → 出图与报告。"""
    parser = argparse.ArgumentParser(description="拟合温度并输出校准图")
    parser.add_argument("--config", default="decision/config.yml", help="配置文件路径")
    parser.add_argument("--checkpoint", default="decision/checkpoints/best.pt", help="checkpoint 路径")
    parser.add_argument("--device", default=None, help="cpu/cuda/mps，默认自动")
    args = parser.parse_args()

    set_seed(42)
    device = get_device(args.device)
    cfg, model = load_checkpoint(args.checkpoint, device)
    tok = load_tokenizer(str(cfg["tokenizer"]["type"]), str(cfg["tokenizer"]["path"]))
    pad_id = tok.pad_id if tok.pad_id is not None else (tok.eos_id if tok.eos_id is not None else 0)
    cal_rows = [
        ddata.encode_row(r, tok, int(cfg["model"]["seq_len"]))
        for r in ddata.explode_records(ddata.load_jsonl(str(cfg["data"]["cal_path"])))
    ]

    cal_cfg = cfg["calibration"]
    parts = collect_logits(model, cal_rows, pad_id, device, int(cfg["training"]["batch_size"]))
    raw_nll = nll_parts(parts, 1.0)
    raw_ece = ece_pooled(parts, 1.0)
    temperature, fit_nll = fit_temperature(
        parts, float(cal_cfg["t_min"]), float(cal_cfg["t_max"]), int(cal_cfg["t_points"])
    )
    cal_ece = ece_pooled(parts, temperature)
    n_rows = sum(int(lb.numel()) for _, lb in parts)
    n_correct = sum(int((lg.argmax(-1) == lb).sum().item()) for lg, lb in parts)
    acc = n_correct / n_rows

    model.temperature = temperature
    save_checkpoint(args.checkpoint, model, cfg)

    report = {
        "n_rows": n_rows,
        "accuracy": acc,
        "raw": {"temperature": 1.0, "nll": raw_nll, "ece": raw_ece},
        "fitted": {"temperature": temperature, "nll": fit_nll, "ece": cal_ece},
    }
    out = Path("decision/docs")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "calibration_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    plot_reliability(parts, temperature, str(out / "calibration.png"))
    plot_pointer_scores(model, cal_rows, pad_id, device, str(out / "pointer_scores.png"))
    print(
        f"cal 切片 n={report['n_rows']} acc={acc:.4f} | "
        f"NLL {raw_nll:.4f} -> {fit_nll:.4f} | ECE {raw_ece:.4f} -> {cal_ece:.4f} | T={temperature:.3f}"
    )
    print(f"图已写出: {out / 'calibration.png'}, {out / 'pointer_scores.png'}（checkpoint 温度已写回）")


if __name__ == "__main__":
    main()
