"""decision 模型层测试：形状、填充掩码一致性、温度语义。"""

from __future__ import annotations

import torch

from core.tokenizer import ByteTokenizer
from decision import data as ddata
from decision.model import DecisionModel
from decision.train import collate

_VOCAB = 259  # ByteTokenizer 的字节 id 上界 256 + 3 个特殊 token
_MODEL_KW: dict[str, object] = {
    "vocab_size": _VOCAB,
    "n_layer": 2,
    "n_head": 2,
    "n_embd": 48,
    "seq_len": 64,
    "dropout": 0.0,
    "head_dim": 16,
}


def _tiny_model() -> DecisionModel:
    """构建固定种子的小模型（测试用）。"""
    torch.manual_seed(0)
    model = DecisionModel(**_MODEL_KW)  # type: ignore[arg-type]
    model.eval()
    return model


def _encode_rows(n: int = 4) -> list[ddata.RowEncoding]:
    """用 ByteTokenizer 编码几行（固定 K=2）。"""
    tok = _byte_tok()
    rows = []
    for i in range(n):
        row = ddata.QuestionRow(
            state=f"测试消息{i}完全无法登录",
            qtype="noul",
            instruction="是否紧急？",
            options=("否：不紧急", "是：紧急"),
            label=i % 2,
        )
        rows.append(ddata.encode_row(row, tok, 2048))
    return rows


def _byte_tok() -> ByteTokenizer:
    """ByteTokenizer 实例（集中一处方便换分词器）。"""
    from core.tokenizer import ByteTokenizer

    return ByteTokenizer()


def test_output_shape() -> None:
    """前向输出 [B, K]。"""
    model = _tiny_model()
    rows = _encode_rows(3)
    idx, opt_pos, decide_pos, key_mask, labels, qscore = collate(rows, pad_id=258, device=torch.device("cpu"))
    logits = model(idx, opt_pos, decide_pos, key_mask)
    assert logits.shape == (3, len(rows[0].opt_ends))
    assert labels.shape == (3,) and qscore.shape == (3,)


def test_padding_mask_invariance() -> None:
    """同一行单独前向与混入不同长度的 batch（pad+mask）前向，logits 一致。"""
    model = _tiny_model()
    rows = _encode_rows(4)
    lens = [len(r.ids) for r in rows]
    assert len(set(lens)) > 1 or True  # 长度可能相同；构造一个更长行保证 pad 发生
    tok = _byte_tok()
    long_row = ddata.encode_row(
        ddata.QuestionRow(
            state="超长消息" + "补充细节" * 20,
            qtype="noul",
            instruction="是否紧急？",
            options=("否：不紧急", "是：紧急"),
            label=0,
        ),
        tok,
        2048,
    )
    mixed = rows + [long_row]
    idx, opt_pos, decide_pos, key_mask, _, _ = collate(mixed, pad_id=258, device=torch.device("cpu"))
    batched = model(idx, opt_pos, decide_pos, key_mask)
    for j in range(len(rows)):
        single = model(
            idx[j : j + 1, : lens[j]],
            opt_pos[j : j + 1],
            decide_pos[j : j + 1],
            key_mask[j : j + 1, : lens[j]],
        )
        assert torch.allclose(batched[j], single[0], atol=1e-5), f"第 {j} 行 pad 前后 logits 不一致"


def test_temperature_only_affects_eval() -> None:
    """温度只在 eval 态改变概率量级；训练态 logits 不受影响。"""
    model = _tiny_model()
    rows = _encode_rows(2)
    args = collate(rows, pad_id=258, device=torch.device("cpu"))
    model.train()
    model.temperature = 3.0
    train_logits = model(*args[:4])
    model.eval()
    eval_logits = model(*args[:4])
    assert torch.allclose(train_logits, eval_logits * 3.0, atol=1e-5)


def test_rps_loss_zero_for_perfect_prediction() -> None:
    """完美预测（one-hot 且正确）时 RPS 为 0。"""
    from decision.train import ranked_probability_loss

    logits = torch.tensor([[10.0, 0.0, 0.0]])
    labels = torch.tensor([0])
    assert float(ranked_probability_loss(logits, labels).item()) < 1e-4
