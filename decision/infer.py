"""推理：一次前向回答全部三原语问题 + 置信度门控。

用法：uv run python -m decision.infer（内置示例消息）
"""

from __future__ import annotations

import argparse
from typing import Any

import torch

from core.tokenizer import TokenizerLike, load_tokenizer
from decision import data as ddata
from decision.checkpoint import load_checkpoint

DEFAULT_GATE = 0.9


def gate_decision(confidence: float, threshold: float = DEFAULT_GATE) -> str:
    """置信度门控：达到阈值自动分流，否则转人工（纯函数，方便测试）。

    Args:
        confidence: top-1 概率。
        threshold: 门控阈值。

    Returns:
        "auto_pass"（自动）或 "human_review"（转人工）。
    """
    return "auto_pass" if confidence >= threshold else "human_review"


def load_decision_model(
    checkpoint_path: str, tokenizer_path: str, device: torch.device | str = "cpu"
) -> tuple[TokenizerLike, Any]:
    """加载决策模型与配套分词器的便捷入口。

    Args:
        checkpoint_path: checkpoint 路径。
        tokenizer_path: tokenizer.json 路径。
        device: 目标设备。

    Returns:
        (分词器, DecisionModel)。
    """
    tok = load_tokenizer("hf_tokenizers", tokenizer_path)
    _, model = load_checkpoint(checkpoint_path, device, tokenizer=tok)
    return tok, model


@torch.no_grad()
def answer(
    model: Any,
    tokenizer: TokenizerLike,
    state: str,
    qids: list[str] | None = None,
    max_len: int = 256,
    gate: float = DEFAULT_GATE,
) -> dict[str, dict[str, object]]:
    """对一条用户消息一次性回答多道题（按选项数分桶各前向一次）。

    Args:
        model: DecisionModel（eval 态，温度生效）。
        tokenizer: 分词器。
        state: 用户消息。
        qids: 要回答的题目 qid 列表，None=全部三道。
        max_len: 最大序列长度。
        gate: 门控阈值。

    Returns:
        qid -> {qtype, options, probabilities, predicted_index, predicted, confidence, gate}。

    Raises:
        KeyError: qid 不在 LABEL_SPACES。
    """
    wanted = qids if qids is not None else list(ddata.LABEL_SPACES)
    rows: dict[int, list[tuple[str, ddata.RowEncoding]]] = {}
    for qid in wanted:
        space = ddata.LABEL_SPACES[qid]
        options = space["options"]
        assert isinstance(options, list), "label_spaces 配置错误"
        row = ddata.QuestionRow(
            state=state,
            qtype=str(space["qtype"]),
            instruction=str(space["instruction"]),
            options=tuple(str(o) for o in options),
            label=0,
        )
        enc = ddata.encode_row(row, tokenizer, max_len)
        rows.setdefault(len(enc.opt_ends), []).append((qid, enc))

    results: dict[str, dict[str, object]] = {}
    device = next(model.parameters()).device
    for _, group in sorted(rows.items()):
        idx = torch.tensor([enc.ids for _, enc in group], dtype=torch.long, device=device)
        opt_pos = torch.tensor([enc.opt_ends for _, enc in group], dtype=torch.long, device=device)
        decide_pos = torch.tensor([enc.decide_pos for _, enc in group], dtype=torch.long, device=device)
        key_mask = torch.ones_like(idx, dtype=torch.bool)
        probs = torch.softmax(model(idx, opt_pos, decide_pos, key_mask), dim=-1).cpu()
        for j, (qid, _) in enumerate(group):
            space = ddata.LABEL_SPACES[qid]
            options = space["options"]
            assert isinstance(options, list), "label_spaces 配置错误"
            p = probs[j]
            pred = int(p.argmax().item())
            conf = float(p[pred].item())
            results[qid] = {
                "qtype": space["qtype"],
                "options": options,
                "probabilities": [round(float(x), 4) for x in p.tolist()],
                "predicted_index": pred,
                "predicted": str(options[pred]),
                "confidence": round(conf, 4),
                "gate": gate_decision(conf, gate),
            }
    return results


def format_results(state: str, results: dict[str, dict[str, object]]) -> str:
    """把 answer 的结果格式化成人读友好的文本。

    Args:
        state: 用户消息。
        results: answer 的返回值。

    Returns:
        多行文本报告。
    """
    qname = {"urgent": "是否紧急(noul)", "intent": "问题分类(choice)", "priority": "处理优先级(score)"}
    lines = [f"用户消息：{state}", "-" * 46]
    for qid, r in results.items():
        options = r["options"]
        assert isinstance(options, list), "options 字段缺失"
        probabilities = r["probabilities"]
        assert isinstance(probabilities, list), "probabilities 字段缺失"
        probs = "  ".join(
            f"{str(o).split('：')[0]} {float(p):.1%}" for o, p in zip(options, probabilities, strict=True)
        )
        gate = "自动分流" if r["gate"] == "auto_pass" else "⚠ 转人工"
        lines.append(
            f"[{qname.get(qid, qid)}] 判定：{r['predicted']}（置信 {r['confidence']:.1%}，{gate}）\n    {probs}"
        )
    return "\n".join(lines)


def main() -> None:
    """推理入口：跑三条内置示例消息。"""
    parser = argparse.ArgumentParser(description="decision 模型推理示例")
    parser.add_argument("--checkpoint", default="decision/checkpoints/best.pt", help="checkpoint 路径")
    parser.add_argument("--device", default=None, help="cpu/cuda/mps，默认自动")
    args = parser.parse_args()

    tok, model = load_decision_model(args.checkpoint, "decision/tokenizer.json", args.device or "cpu")
    examples = [
        "我们团队在报销系统上付款完全无法完成，整个团队的数据丢失，请帮忙看看。",
        "我在考勤系统上怎么设置自动提醒，谢谢。",
        "几位同事在办公客户端上要投诉客服响应太慢，麻烦尽快回复。",
    ]
    for state in examples:
        print(format_results(state, answer(model, tok, state)))
        print()


if __name__ == "__main__":
    main()
