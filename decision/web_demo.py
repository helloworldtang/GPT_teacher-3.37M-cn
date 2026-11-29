"""决策模型 Web Demo：输入一条用户消息，一次前向回答三道题并给出置信度门控结论。

独立于 train/web_demo.py（零侵入），需先完成训练与校准：
    uv run python -m decision.train && uv run python -m decision.calibrate
启动：uv run python decision/web_demo.py
"""

from __future__ import annotations

import sys
from typing import Any

from decision.infer import DEFAULT_GATE, answer, format_results, load_decision_model

_CHECKPOINT = "decision/checkpoints/best.pt"
_TOKENIZER = "decision/tokenizer.json"


def _load() -> tuple[Any, Any]:
    """加载模型，缺失时给出可行动的提示后退出。

    Returns:
        (分词器, 模型)。
    """
    try:
        return load_decision_model(_CHECKPOINT, _TOKENIZER, "cpu")
    except FileNotFoundError:
        print("未找到 decision/checkpoints/best.pt——先跑训练与校准：")
        print("  uv run python -m decision.train --config decision/config.yml")
        print("  uv run python -m decision.calibrate --config decision/config.yml")
        sys.exit(1)


def predict(message: str) -> str:
    """对一条用户消息跑三原语判定并格式化输出。

    Args:
        message: 用户消息文本。

    Returns:
        格式化报告文本。
    """
    if not message.strip():
        return "请输入一条用户消息。"
    results = answer(model, tok, message, gate=DEFAULT_GATE)
    auto = all(r["gate"] == "auto_pass" for r in results.values())
    header = "✅ 三道题置信度均达标，可自动分流" if auto else "⚠️ 存在低置信判定，建议转人工复核"
    return header + "\n\n" + format_results(message, results)


if __name__ == "__main__":
    import gradio as gr

    tok, model = _load()

    with gr.Blocks(title="decision 决策模型 Demo") as demo:
        gr.Markdown(
            "## decision：从 0 到 1 训练的决策模型\n不生成文本——一次前向直接输出每道题各选项的概率，低置信自动转人工。"
        )
        msg = gr.Textbox(
            label="用户消息", placeholder="例：我们团队在报销系统上付款完全无法完成，整个团队的数据丢失，请帮忙看看。"
        )
        btn = gr.Button("判定")
        out = gr.Textbox(label="判定结果", lines=12)
        btn.click(predict, inputs=[msg], outputs=[out])
        msg.submit(predict, inputs=[msg], outputs=[out])

    demo.launch()
