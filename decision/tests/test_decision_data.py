"""decision 数据层测试：确定性、标签合法性、编码位置正确性。"""

import pytest

from core.tokenizer import ByteTokenizer
from decision import data as ddata


def test_build_records_deterministic() -> None:
    """同 seed 生成逐条一致（可复现）。"""
    a = ddata.build_records(20, seed=7)
    b = ddata.build_records(20, seed=7)
    assert a == b


def test_records_carry_all_three_questions() -> None:
    """每条记录带 urgent/intent/priority 三道题且标签在选项数范围内。"""
    recs = ddata.build_records(12, seed=3)
    for rec in recs:
        questions = rec["questions"]
        assert isinstance(questions, dict)
        assert set(questions) == {"urgent", "intent", "priority"}
        for _qid, q in questions.items():
            assert isinstance(q, dict)
            options = q["options"]
            assert isinstance(options, list)
            label = q["label"]
            assert isinstance(label, int)
            assert 0 <= label < len(options)


def test_labels_match_construction_rule() -> None:
    """紧急标记与标签严格对应（noul 为真 ⇔ 消息含紧急标记）。"""
    recs = ddata.build_records(200, seed=11)
    n_urgent = 0
    for rec in recs:
        state = str(rec["state"])
        questions = rec["questions"]
        assert isinstance(questions, dict)
        urgent_q = questions["urgent"]
        assert isinstance(urgent_q, dict)
        has_marker = any(m in state for m in ["完全无法", "一直失败", "数据丢失", "已经好几天了"])
        assert urgent_q["label"] == int(has_marker)
        n_urgent += int(urgent_q["label"] == 1)
    assert n_urgent > 0, "样例中应存在紧急样本"


def test_splits_disjoint_ids() -> None:
    """三个切分的记录 id 互斥（记录级切分纪律）。"""
    cfg: dict[str, object] = {
        "data": {"seed": 42, "train_records": 30, "val_records": 10, "cal_records": 10, "test_records": 6},
    }
    train_r, val_r, cal_r, test_r = ddata.make_splits(cfg)
    ids = [str(r["id"]) for r in train_r + val_r + cal_r + test_r]
    assert len(ids) == len(set(ids))
    assert len(train_r) == 30 and len(val_r) == 10 and len(cal_r) == 10 and len(test_r) == 6


def test_encode_row_positions_and_decode_back() -> None:
    """选项位置单调递增且逐段解码回原选项文本。"""
    tok = ByteTokenizer()
    recs = ddata.build_records(4, seed=5)
    for row in ddata.explode_records(recs):
        enc = ddata.encode_row(row, tok, 2048)
        k = len(row.options)
        assert len(enc.opt_ends) == k
        assert enc.decide_pos == len(enc.ids) - 1
        assert all(enc.opt_ends[i] < enc.opt_ends[i + 1] for i in range(k - 1))
        assert enc.opt_ends[-1] < enc.decide_pos
        start = 1
        for i, end in enumerate(enc.opt_ends):
            seg = tok.decode(enc.ids[start : end + 1])
            assert f"【{row.options[i]}】" in seg
            start = end + 1


def test_iter_batches_uniform_k() -> None:
    """同 batch 内选项数一致（collate 的前置契约）。"""
    tok = ByteTokenizer()
    rows = ddata.explode_records(ddata.build_records(9, seed=2))
    encs = [ddata.encode_row(r, tok, 2048) for r in rows]
    for batch in ddata.iter_batches(encs, 4, shuffle=False):
        ks = {len(r.opt_ends) for r in batch}
        assert len(ks) == 1
    with pytest.raises(StopIteration):
        next(iter(ddata.iter_batches([], 4, shuffle=False)))
