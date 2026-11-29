# decision 模块设计（从 0 到 1 训练一个决策模型）

> 教学定位：独立式（先 B）——只讲决策模型三原语，不与 train/ 生成式对比（有效果后再考虑对比式）。
> 架构思想来源：jaredpalmer/kev（Apache-2.0 公开仓）与 Laya 的公开解读，转译为教学实现；不含任何私有数据。

## 1. 任务与业务场景

客服消息分流（合成数据）：给定一条用户消息（state），一次前向回答三类问题：

| 原语 | 问题 | 选项（固定） | 标签来源 |
|---|---|---|---|
| noul | 这条消息是否紧急？ | 否 / 是（K=2） | 规则词表，程序判定 |
| choice | 属于哪类问题？ | 登录问题 / 支付问题 / 功能咨询 / 投诉反馈（K=4） | 模板家族即标签 |
| score | 处理优先级？ | 低 / 中 / 高（K=3，有序） | 规则（紧急∧影响多人→高…） |

三类题共享同一条 state，各自独立成行（问题隔离的教学简化版，见 §6 局限）。

## 2. 序列格式（文本标记 + 程序化定位）

```
<bos> 用户消息：{state}\n问题：{instruction}\n选项：【选项1】【选项2】…【选项K】判定：<eos>
```

- 不给分词器加新 token：标记就是普通文本（`【】`/`判定：`），**位置由构造方记账**——
  分段独立编码拼接（边界与整句编码可能有细微差异，教学取舍，DESIGN 记录在案）；
- `opt_end_pos[i]` = 第 i 个选项段最后一个 token 的位置；`decide_pos` = 行尾 `<eos>` 位置；
- 因果注意力下：h[decide] 看得到 state+问题+全部选项；h[选项i末尾] 只看得到 state+问题+选项i——
  这就是"读出位置"的全部秘密（kev 同款机制）。

## 3. 模型

- Backbone：复用 `core.model.Block`（GQA+SwiGLU+RMSNorm+RoPE，因果），4 层 / 4 头 / n_embd 192；
  **use_flash=False**——填充 batch 需要显式掩码（flash 路径不收 mask），CPU/MPS 规模无性能诉求；
- PointerHead：q/k 两个 Linear（head_dim 64），
  logits = k(h_opt)·q(h_decide)/√head_dim → [B, K]；从零训练、保持 fp32；
- 损失：CE；score 行可加 RPS（ranked probability score，`ord_weight`，教"有序档位"）；
- 温度：模型属性 `temperature`（默认 1.0），**只在 eval/推理时除**，校准后写回 checkpoint。

## 4. 数据纪律（公开方法论）

- 记录级切分（train/val/cal = 480/96/120 条记录），固定 seed，可复现；
- 标签全部由规则/程序计算，零标注噪声；
- README 明确讲"评测记录混进训练集指标会虚高"（通用方法论表述，不涉及任何私有数据）。

## 5. 校准与可视化（M2）

- 温度拟合：[0.25, 4.0] 的 121 点对数网格，cal 切片上最小化 NLL（kev 同款）；
- ECE 可靠性图（10 bin）：校准前后两条曲线 → `decision/docs/calibration.png`；
- 指针打分可视化：单条样本各选项得分条形图 → `decision/docs/pointer_scores.png`；
- 可视化规范遵循仓规（中文字体 rcParams、色标手动固定、竖排中文 label 禁止）。

## 6. 与上游（kev）的刻意简化（README 会写）

| kev | 本模块 | 教学取舍 |
|---|---|---|
| 问题隔离 block-causal 掩码 | 因因果果，后面的选项能看到前面的选项 | 掩码版留作进阶练习 |
| state 共享前缀只编码一次 | 每行独立编码 | 简单优先，README 指出优化方向 |
| 特殊 token 复用/防伪造 | 普通文本标记 | 无分词器改动，教学实现零侵入 |
| per-type 选项不同损失 | CE + 可选 RPS | 保留"有序"这一个进阶点 |

## 7. 验收（M1-M3）

- 三清：ruff check/format + mypy strict（decision.tests 豁免 untyped-def，与 core.tests 同待遇）；
- 新增 `decision/tests/`：数据确定性/标签合法、模型形状与因果性质、温度拟合降 NLL、门控逻辑；
- 红线四条照常全过（本模块零改动 core/train/distill，金样本回归应零变化）。
