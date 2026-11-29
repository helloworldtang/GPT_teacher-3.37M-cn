"""decision 校准与推理测试：温度拟合降 NLL、ECE 界、门控逻辑。"""

import torch

from decision.calibrate import ece, fit_temperature, nll
from decision.infer import gate_decision


def test_fit_temperature_reduces_nll() -> None:
    """对人为升温的 logits，拟合温度应把 NLL 降到低于 T=1 的水平。"""
    torch.manual_seed(0)
    true_probs = torch.softmax(torch.randn(200, 3), dim=-1)
    labels = torch.multinomial(true_probs, 1).squeeze(-1)
    idx = torch.arange(200)
    raw = torch.log(true_probs[idx, labels].clamp_min(1e-9)) - torch.log(
        torch.full((200,), 1.0 / 3)
    )  # 构造与标签相关的“干净” logits 基底
    logits = raw.unsqueeze(-1) * torch.tensor([[1.0, -0.5, -0.5]])  # [N,3] 与 one-hot 同向
    base_nll = nll(logits, labels, 1.0)
    t, fit_nll = fit_temperature([(logits, labels)], 0.25, 4.0, 121)
    assert fit_nll <= base_nll + 1e-6, "拟合温度不应抬高 NLL"
    assert 0.25 - 1e-6 <= t <= 4.0 + 1e-6  # logspace 端点有浮点误差


def test_ece_perfect_confidence_is_zero() -> None:
    """每条都 100% 置信且全对时 ECE=0。"""
    logits = torch.tensor([[100.0, 0.0], [100.0, 0.0]])
    labels = torch.tensor([0, 0])
    assert ece(logits, labels) == 0.0


def test_ece_miscalculated_confidence_positive() -> None:
    """高置信但全错时 ECE 接近 1。"""
    logits = torch.tensor([[100.0, 0.0], [100.0, 0.0]])
    labels = torch.tensor([1, 1])
    assert ece(logits, labels) > 0.9


def test_gate_decision_threshold() -> None:
    """门控纯函数：达到阈值自动分流，否则转人工。"""
    assert gate_decision(0.95) == "auto_pass"
    assert gate_decision(0.9) == "auto_pass"
    assert gate_decision(0.89) == "human_review"
    assert gate_decision(0.5, threshold=0.5) == "auto_pass"
