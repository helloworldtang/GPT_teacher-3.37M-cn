# decision — 从 0 到 1 训练一个决策模型

不生成文本的模型：给定一段材料（state）和一组**限定选项的问题**，一次前向直接输出每个选项的概率。这是 Jev / Kev / Laya 这类"决策模型"的教学实现，约 **1.8M 参数，CPU/MPS 几分钟可训**。

架构思想来源：[jaredpalmer/kev](https://github.com/jaredpalmer/kev)（Apache-2.0）与 Laya 的公开解读；数据为程序化合成的客服分流场景，零标注噪声。

## 效果一览

| 指标 | 结果 |
|------|------|
| 参数量 | 1.80M（4 层因果 Transformer + 指针头，复用 core 的 Block） |
| 训练耗时 | MPS 约 60 秒 / CPU 数分钟 |
| 验证集准确率 | 98.6%（288 行，val，兼作早停） |
| 独立测试准确率 | **97.8%**（180 行，test 只读一次），校准后 ECE 0.018（T=1.072） |
| 分布外准确率 | **约 51%**（23 条手写真实风格消息，见"已知边界"） |

> 注：小数据 + 早停的训练在 MPS 上有运行间方差（同一配置多次训练 val 在 0.92~0.97 间波动），上表为交付 checkpoint 的实测。

## 快速开始

```bash
# 1. 训练（数据不存在时自动合成落盘）
uv run python -m decision.train --config decision/config.yml

# 2. 温度校准（拟合 T 写回 checkpoint，出可靠性图）
uv run python -m decision.calibrate --config decision/config.yml

# 3. 推理示例（三条内置消息）
uv run python -m decision.infer

# 4. Web Demo
uv run python decision/web_demo.py
```

## 三种"问题"（三原语）

一次请求可以混着提，所有问题共享同一条 state，但各自独立成行：

| 原语 | 问题 | 选项 |
|------|------|------|
| noul | 这条消息是否紧急？ | 否 / 是 |
| choice | 属于哪类问题？ | 登录问题 / 支付问题 / 功能咨询 / 投诉反馈 |
| score | 处理优先级？ | 低 / 中 / 高（有序，训练可加 RPS 损失） |

## 序列怎么拼，分数从哪来

每道题独立编码成一行：

```text
<bos> 用户消息：{state}
问题：{instruction}
选项：【选项1】【选项2】…【选项K】判定： <eos>
```

模型是**因果**的（只能看左边），所以：

- `h[选项i末尾]` 只看得到 state + 问题 + 选项 i 自己；
- `h[行尾判定位]` 看得到 state + 问题 + **全部选项**。

**指针头（PointerHead）**就两个小投影矩阵：拿"判定位"的隐状态当 query，每个"选项末尾"的隐状态当 key，内积打分再 softmax——K 个选项的概率一次算完，全程没有任何文本生成。位置是我们构造序列时自己记的账（`data.encode_row`），不依赖分词器加特殊 token。

## 温度校准（模型出厂的最后一道工序）

原始 logits 的"自信"不可信：训练越充分越容易过度自信。校准做法：在**独立于训练集的 cal 切片**上，用网格搜索找一个温度 T，让模型概率与真实正确率对齐（最小化 NLL）。校准前后各画一条"可靠性图"（`docs/calibration.png`）——对角线就是完美校准。

配套纪律：**评测记录混进训练集，指标会虚高**。本模块按记录级切分 train/val/cal，三个切分 id 互斥（`tests/test_data.py::test_splits_disjoint_ids` 固定了这条纪律）。

## 置信度门控（以及它的边界）

输出概率的用处不止 argmax：置信度低于阈值（默认 0.9）就转人工。**门控的价值不是让模型更准，而是让错误可拦截。**

但门控有边界：24 条真实风格消息的分布外实测中，模型犯了 26 次"高置信（≥90%）错误"，门控只拦下 17 次——**校准只对训练同分布成立，分布外模型会"坚定地错"**。这与公开文献一致（Laya 的英文 checkpoint 碰高棉语：0.000 准确率 @ 0.952 置信度）。

## 已知边界（重要）

- **同分布 97~98%，分布外约 51%**：模型学到的是合成模板的**标记词捷径**（"紧急"=URGENT_MARKERS 词表），不是语义。真实话术换掉标记词就塌。这不是 bug，是小模板合成数据的固有属性；
- **调参救不了分布外（已实证）**：把标记词池扩 3 倍（4→10）、意图短语翻倍、训练时随机化问题问法之后，同分布 test 96.0%→97.8%，分布外 47%→51%——边缘改善，天花板就在那。分布外只能靠真实语料解决（见进阶练习"真实语料适配器"）；
- 推论：**拿"同分布高分"当"可用"是决策模型最常见的误读**——评测分布必须覆盖真实使用分布；
- 训练在 MPS 上有运行间方差（±3pp 级），复现实验时固定 seed 并多次确认。

## 来源致谢

架构思想与评测纪律来自公开项目：[jaredpalmer/kev](https://github.com/jaredpalmer/kev)（指针头/温度拟合/冻结套件）、[gulucaptain/Chinese-Jev](https://github.com/gulucaptain/Chinese-Jev)（数据管线纪律：组级切分、精确去重、软目标、独立 test 只读一次）与 Laya 的公开解读（三原语与门控叙事）。本模块为其 CPU 级教学实现，不含任何私有数据。

## 与上游（kev）的刻意差异

| 上游做法 | 本模块 | 进阶练习方向 |
|---|---|---|
| block-causal 掩码让选项互不可见（kev） | 后面的选项能看到前面的选项 | 把 mask 换成选项隔离掩码 |
| state 共享前缀只编码一次（kev） | 每行独立编码 | 前缀 KV 共享 |
| 分词器特殊 token + 防伪造（kev） | 普通文本标记 | 设计防伪造的标记方案 |
| 温度拟合在 held-out 数据集池（kev） | cal 切片（记录级独立） | 构造"完全没见过"的数据集池再拟合 |
| 软目标（gold 是概率分布）（kev/Chinese-Jev） | 硬标签 | 给 loss 加软目标支持 |
| 逐题型温度（Chinese-Jev） | 单一全局温度 | 拆分 per-type 温度做对比实验 |
| 组级连通分量切分 + 精确去重（Chinese-Jev） | 记录级切分 + 精确去重 | 引入 group_key 的家族切分 |
| 真实语料适配器管线（Chinese-Jev 48 个数据源） | 合成模板数据 | 接公开中文分类数据集做适配器 |
| 学习型动作头 act_head（Laya） | 固定阈值门控 | 把"该不该转人工"做成可学习输出 |

## 文件导览

```text
decision/
├── DESIGN.md        设计决策与取舍（先读这个）
├── config.yml       数据/模型/训练/校准全部配置
├── data.py          合成数据、记录级切分、序列构造与位置定位
├── model.py         DecisionModel = core.Block 堆叠 + PointerHead
├── train.py         训练循环（warmup+cosine、RPS 损失、早停）
├── calibrate.py     温度拟合、ECE、可靠性图、打分可视化
├── infer.py         一次前向回答全部问题 + 置信度门控
├── evaluate.py      独立测试评测（test 只读一次的纪律入口）
├── web_demo.py      独立 Web Demo（不依赖 train/ 的服务）
├── checkpoint.py    checkpoint 读写唯一入口（含词表口径闸门）
├── docs/            calibration.png / pointer_scores.png / calibration_report.json
└── tests/           14 个测试（确定性/形状/掩码一致性/校准/门控）
```

## 测试

```bash
uv run pytest decision/tests/ -q   # 14 passed
```
