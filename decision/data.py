"""数据层：合成客服消息三原语数据集、记录级切分、序列构造与位置定位。

标签全部由规则/程序计算（零标注噪声），切分固定 seed 可复现。
评测记录若混进训练集，指标会虚高——记录级切分是本模块的硬纪律。
"""

from __future__ import annotations

import json
import os
import random
from collections.abc import Iterator
from dataclasses import dataclass

from core.tokenizer import TokenizerLike
from core.utils import ensure_dir

# 三道题的固定选项空间（qid -> qtype/指令/选项）。config.yml 的 label_spaces 与此必须一致，train 启动时断言。
LABEL_SPACES: dict[str, dict[str, object]] = {
    "urgent": {
        "qtype": "noul",
        "instruction": "这条用户消息是否属于紧急问题？",
        "options": ["否：不是紧急问题", "是：属于紧急问题"],
    },
    "intent": {
        "qtype": "choice",
        "instruction": "这条消息属于哪类问题？",
        "options": ["登录问题", "支付问题", "功能咨询", "投诉反馈"],
    },
    "priority": {
        "qtype": "score",
        "instruction": "这条消息的处理优先级？",
        "options": ["低：常规处理", "中：尽快处理", "高：立即处理"],
    },
}

# choice 选项到意图家族的映射（模板生成的锚点，同时也是标签本身）。
_INTENT_OPTIONS: list[str] = ["登录问题", "支付问题", "功能咨询", "投诉反馈"]

_SYSTEMS: list[str] = ["考勤系统", "报销系统", "企业门户", "办公客户端", "项目管理系统", "审批中心"]
_SUBJECTS: list[str] = ["我", "我们团队", "我们部门", "几位同事", "新来的同事"]

# 紧急/影响面标记：程序化标签的判定依据，消息由这些标记拼装，标签永远可复算。
# （正典单点：测试与文档引用这里，勿复制词表。）
URGENT_MARKERS: list[str] = [
    "完全无法", "一直失败", "数据丢失", "已经好几天了", "彻底用不了", "反复报错",
    "急等着用", "影响交付", "耽误大事", "卡了整整一天",
]
_SCALE_MARKERS: list[str] = ["整个团队", "所有同事", "全部门", "全公司的人", "好几个项目组"]

_INTENT_CORE: dict[str, list[str]] = {
    "登录问题": [
        "登录不上账号", "登录时提示密码错误", "验证码一直收不到",
        "账号被锁住了解不开", "扫码登录没反应", "改完密码还是登不进去",
    ],
    "支付问题": [
        "报销单提交后一直没到账", "付款页面点不开", "发票信息填不了",
        "付款的时候银行接口报错", "报销金额和发票对不上", "收款账户绑定失败",
    ],
    "功能咨询": [
        "怎么设置自动提醒", "在哪里导出考勤记录", "有没有假勤统计功能",
        "审批流程能不能加个抄送", "手机端能不能改头像", "日历同步怎么配置",
    ],
    "投诉反馈": [
        "这个页面设计得太难用了", "要投诉客服响应太慢", "反馈一个体验问题",
        "弹窗广告关不掉很影响使用", "搜索结果排序乱七八糟", "消息通知一天响个不停",
    ],
}
_INTENT_URGENT_EXTRA: dict[str, list[str]] = {
    "登录问题": ["完全无法登录", "登录一直失败", "谁都无法正常登录", "登录功能瘫痪了"],
    "支付问题": ["付款完全无法完成", "支付一直失败", "付款功能彻底不能用", "支付通道全部报错"],
    "功能咨询": [],
    "投诉反馈": [],
}
_TAILS: list[str] = ["请帮忙看看", "麻烦尽快回复", "在线等", "谢谢", "辛苦处理一下", "拜托了"]

# 训练时随机替换的问题问法（评测口径保持标准问法，教"问法不变性"）。
_INSTRUCTION_VARIANTS: dict[str, list[str]] = {
    "urgent": ["这条用户消息是否属于紧急问题？", "这条消息急不急？", "需要马上处理吗？"],
    "intent": ["这条消息属于哪类问题？", "消息内容归类为哪一类？", "这个消息反映的是哪方面的事？"],
    "priority": ["这条消息的处理优先级？", "该按什么优先级处理？", "处理的轻重缓急如何？"],
}


@dataclass(frozen=True)
class QuestionRow:
    """一条待训练的（state, 问题）样本，三类原语统一为 K 选 1。

    Attributes:
        state: 用户消息原文（同一记录的多道题共享）。
        qtype: 原语类型，"noul" / "choice" / "score"。
        instruction: 问题指令。
        options: 选项文本列表（K 个）。
        label: 正确选项下标。
    """

    state: str
    qtype: str
    instruction: str
    options: tuple[str, ...]
    label: int


@dataclass(frozen=True)
class RowEncoding:
    """一条样本的编码结果：token 序列与读出位置。

    Attributes:
        ids: token id 序列（含首尾特殊 token）。
        opt_ends: 每个选项段最后一个 token 的位置，长度等于选项数 K。
        decide_pos: 判定读出位置（行尾 eos）。
        label: 正确选项下标。
        qtype: 原语类型。
    """

    ids: list[int]
    opt_ends: list[int]
    decide_pos: int
    label: int
    qtype: str


def _pick(rng: random.Random, pool: list[str]) -> str:
    """从候选池等概率取一个元素。

    Args:
        rng: 随机源。
        pool: 候选列表。

    Returns:
        选中的元素。
    """
    return pool[rng.randrange(len(pool))]


def _make_message(rng: random.Random, intent: str, urgent: bool, wide: bool) -> str:
    """按意图/紧急/影响面拼装一条合成客服消息。

    Args:
        rng: 随机源。
        intent: 意图家族名（必须是 _INTENT_OPTIONS 之一）。
        urgent: 是否注入紧急标记。
        wide: 是否注入影响面标记（仅紧急时生效）。

    Returns:
        消息文本。
    """
    subject = _pick(rng, _SUBJECTS)
    system = _pick(rng, _SYSTEMS)
    if urgent and intent in ("登录问题", "支付问题"):
        extras = _INTENT_URGENT_EXTRA[intent]
        core = _pick(rng, extras) if extras else _pick(rng, _INTENT_CORE[intent])
        if wide:
            subject = _pick(rng, _SCALE_MARKERS)
        # 不变量：紧急消息必含至少一个 URGENT_MARKERS 标记（test_labels_match_construction_rule 依赖）。
        core = f"{core}，{_pick(rng, URGENT_MARKERS)}"
    else:
        core = _pick(rng, _INTENT_CORE[intent])
    tail = _pick(rng, _TAILS)
    return f"{subject}在{system}上{core}，{tail}。"


def _labels_for(intent: str, urgent: bool, wide: bool) -> dict[str, int]:
    """由拼装参数反推三道题的标签（与 _make_message 的构造规则严格对应）。

    Args:
        intent: 意图家族名。
        urgent: 是否紧急。
        wide: 是否影响面大。

    Returns:
        qid -> 标签下标。
    """
    priority = 2 if (urgent and wide) else (1 if urgent else 0)
    return {"urgent": int(urgent), "intent": _INTENT_OPTIONS.index(intent), "priority": priority}


def build_records(
    n_records: int,
    seed: int,
    start_id: int = 0,
    vary_instruction: bool = False,
) -> list[dict[str, object]]:
    """确定性生成合成客服记录（含三道题与程序化标签）。

    Args:
        n_records: 记录条数。
        seed: 随机种子（决定消息拼装与类别分布）。
        start_id: 记录 id 起始编号（保证不同切分间 id 唯一）。
        vary_instruction: 是否随机化问题问法（仅训练切分启用；评测口径保持标准问法）。

    Returns:
        记录列表，每条含 state 与 urgent/intent/priority 三道题。
    """
    rng = random.Random(seed)
    records: list[dict[str, object]] = []
    for i in range(n_records):
        intent = _INTENT_OPTIONS[i % len(_INTENT_OPTIONS)]
        # 紧急只可能出现在登录/支付两类；影响面只在紧急时才有意义。
        urgent_allowed = intent in ("登录问题", "支付问题")
        urgent = urgent_allowed and rng.random() < 0.4
        wide = urgent and rng.random() < 0.4
        state = _make_message(rng, intent, urgent, wide)
        labels = _labels_for(intent, urgent, wide)
        questions: dict[str, dict[str, object]] = {}
        for qid, space in LABEL_SPACES.items():
            options = space["options"]
            assert isinstance(options, list), "label_spaces 配置错误"
            instruction = str(space["instruction"])
            if vary_instruction:
                instruction = _INSTRUCTION_VARIANTS[qid][rng.randrange(len(_INSTRUCTION_VARIANTS[qid]))]
            questions[qid] = {
                "type": space["qtype"],
                "instruction": instruction,
                "options": options,
                "label": labels[qid],
            }
        records.append({"id": f"rec-{start_id + i:05d}", "state": state, "questions": questions})
    return records


def _dedup(records: list[dict[str, object]]) -> list[dict[str, object]]:
    """按 (state, questions 序列化) 精确去重——重复输入配冲突目标会教坏模型。

    Args:
        records: 记录列表。

    Returns:
        去重后的记录列表（保持原顺序）。
    """
    seen: set[str] = set()
    out: list[dict[str, object]] = []
    for rec in records:
        questions = rec["questions"]
        assert isinstance(questions, dict), "questions 字段缺失"
        key = str(rec["state"]) + "|" + json.dumps(questions, ensure_ascii=False, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        out.append(rec)
    return out


def make_splits(
    cfg: dict[str, object],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    """按配置生成记录级 train/val/cal/test 四个切分（id 空间互斥、精确去重）。

    test 是独立测试切分：不参与早停、不参与温度拟合，只做一次性最终评测——
    用于校准的 validation 上的指标不是独立测试结果。

    Args:
        cfg: decision 模块配置字典（data 段）。

    Returns:
        (train_records, val_records, cal_records, test_records)。
    """
    data_cfg = cfg["data"]
    assert isinstance(data_cfg, dict), "data 配置缺失"
    seed = int(data_cfg["seed"])
    n_train = int(data_cfg["train_records"])
    n_val = int(data_cfg["val_records"])
    n_cal = int(data_cfg["cal_records"])
    n_test = int(data_cfg.get("test_records", 0))
    train = _dedup(build_records(n_train, seed=seed, start_id=0, vary_instruction=True))
    val = _dedup(build_records(n_val, seed=seed + 1, start_id=n_train))
    cal = _dedup(build_records(n_cal, seed=seed + 2, start_id=n_train + n_val))
    test = _dedup(build_records(n_test, seed=seed + 3, start_id=n_train + n_val + n_cal))
    return train, val, cal, test


def explode_records(records: list[dict[str, object]]) -> list[QuestionRow]:
    """把记录展开成（state, 问题）行：一道题一行，同记录的多道题共享 state。

    Args:
        records: build_records 产出的记录列表。

    Returns:
        QuestionRow 列表。
    """
    rows: list[QuestionRow] = []
    for rec in records:
        state = str(rec["state"])
        questions = rec["questions"]
        assert isinstance(questions, dict), "questions 字段缺失"
        for qid in LABEL_SPACES:
            q = questions[qid]
            assert isinstance(q, dict), "question 字段缺失"
            options = tuple(str(o) for o in q["options"])
            label = q["label"]
            assert isinstance(label, int), "label 必须是整数下标"
            rows.append(
                QuestionRow(
                    state=state,
                    qtype=str(q["type"]),
                    instruction=str(q["instruction"]),
                    options=options,
                    label=label,
                )
            )
    return rows


def encode_row(row: QuestionRow, tokenizer: TokenizerLike, max_len: int) -> RowEncoding:
    """把一行样本编码为 token 序列并定位读出位置（分段独立编码，见 DESIGN.md §2）。

    Args:
        row: 待编码样本。
        tokenizer: 统一接口分词器。
        max_len: 最大序列长度（含首尾特殊 token）。

    Returns:
        RowEncoding（ids / opt_ends / decide_pos / label / qtype）。
    """

    def enc(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    state = row.state
    head_ids = enc(f"用户消息：{state}\n问题：{row.instruction}\n选项：")
    opt_segments = [enc(f"【{o}】") for o in row.options]
    tail_ids = enc("判定：")
    total = 1 + len(head_ids) + sum(len(s) for s in opt_segments) + len(tail_ids) + 1
    # 超长时按比例截短 state 重算（合成数据通常触不到；兜底保证不越 seq_len）。
    while total > max_len - 2 and len(state) > 8:
        state = state[: int(len(state) * 0.9)]
        head_ids = enc(f"用户消息：{state}\n问题：{row.instruction}\n选项：")
        total = 1 + len(head_ids) + sum(len(s) for s in opt_segments) + len(tail_ids) + 1

    ids: list[int] = [tokenizer.bos_id if tokenizer.bos_id is not None else 0]
    ids.extend(head_ids)
    opt_ends: list[int] = []
    for seg in opt_segments:
        ids.extend(seg)
        opt_ends.append(len(ids) - 1)
    ids.extend(tail_ids)
    if tokenizer.eos_id is not None:
        ids.append(tokenizer.eos_id)
    return RowEncoding(ids=ids, opt_ends=opt_ends, decide_pos=len(ids) - 1, label=row.label, qtype=row.qtype)


def save_jsonl(records: list[dict[str, object]], path: str) -> None:
    """记录列表写 jsonl（目录不存在则创建）。

    Args:
        records: 记录列表。
        path: 输出文件路径。
    """
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_jsonl(path: str) -> list[dict[str, object]]:
    """读取 jsonl 记录列表。

    Args:
        path: 文件路径。

    Returns:
        记录列表。

    Raises:
        FileNotFoundError: 文件不存在。
    """
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def iter_batches(
    rows_enc: list[RowEncoding], batch_size: int, shuffle: bool, seed: int = 0
) -> Iterator[list[RowEncoding]]:
    """按 (选项数 K, 长度) 分桶产出均匀 batch——同 batch 内 K 必须一致。

    Args:
        rows_enc: 已编码行。
        batch_size: batch 大小。
        shuffle: 是否打乱桶间顺序（训练 True，评估 False）。
        seed: 打乱用的种子。

    Yields:
        RowEncoding batch（内部 K 相同）。
    """
    by_k: dict[int, list[RowEncoding]] = {}
    for r in rows_enc:
        by_k.setdefault(len(r.opt_ends), []).append(r)
    buckets: list[list[RowEncoding]] = []
    rng = random.Random(seed)
    for k in sorted(by_k):
        group = sorted(by_k[k], key=lambda r: len(r.ids))
        for start in range(0, len(group), batch_size):
            buckets.append(group[start : start + batch_size])
    if shuffle:
        rng.shuffle(buckets)
    yield from buckets
