"""模型层：因果 Backbone（复用 core.Block）+ PointerHead + 温度。

读出机制（kev 同款）：每个选项段末尾的隐状态当 key，判定位置的隐状态当 query，
内积打分——从零训练、保持 fp32；温度只在 eval/推理时生效。
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from core.model import Block, RMSNorm


class PointerHead(nn.Module):
    """指针读出头：q/k 两个投影，选项隐状态与判定隐状态做内积打分（不含温度，见 DecisionModel）。"""

    def __init__(self, n_embd: int, head_dim: int) -> None:
        """初始化读出头。

        Args:
            n_embd: 隐状态维度。
            head_dim: q/k 投影维度。
        """
        super().__init__()
        self.head_dim = head_dim
        self.q_proj = nn.Linear(n_embd, head_dim, bias=False)
        self.k_proj = nn.Linear(n_embd, head_dim, bias=False)

    def forward(self, h_decide: Tensor, h_opts: Tensor) -> Tensor:
        """对一批样本的 K 个选项打分。

        Args:
            h_decide: 判定位置隐状态，[B, D]。
            h_opts: 各选项末尾隐状态，[B, K, D]。

        Returns:
            未施温的 logits，[B, K]。
        """
        q: Tensor = self.q_proj(h_decide)  # [B, Hd]
        k: Tensor = self.k_proj(h_opts)  # [B, K, Hd]
        logits: Tensor = (k @ q.unsqueeze(-1)).squeeze(-1) / math.sqrt(self.head_dim)
        return logits


class DecisionModel(nn.Module):
    """决策模型：因果 Transformer 编码整行序列，指针头在标记位置读出 K 个选项分数。

    Example:
        >>> model = DecisionModel(vocab_size=770, n_layer=4, n_head=4, n_embd=192, seq_len=256, dropout=0.1)
        >>> logits = model(idx, opt_pos, decide_pos, key_mask)
    """

    def __init__(
        self,
        vocab_size: int,
        n_layer: int,
        n_head: int,
        n_embd: int,
        seq_len: int,
        dropout: float,
        head_dim: int = 64,
    ) -> None:
        """初始化模型。

        Args:
            vocab_size: 词表大小。
            n_layer: Transformer 层数（复用 core.Block，因果注意力）。
            n_head: 注意力头数。
            n_embd: 隐状态维度。
            seq_len: 最大序列长度。
            dropout: dropout 概率。
            head_dim: 指针头投影维度。
        """
        super().__init__()
        self.seq_len = seq_len
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        # use_flash=False：填充 batch 需要显式掩码，flash 路径不收 mask（见 DESIGN.md §3）。
        self.blocks = nn.ModuleList([Block(n_embd, n_head, dropout, use_flash=False) for _ in range(n_layer)])
        self.norm = RMSNorm(n_embd)
        self.pointer = PointerHead(n_embd, head_dim)
        # 温度的唯一落点：训练恒 1.0，校准后写回；不进 state_dict，由 checkpoint 单独持久化。
        self.temperature: float = 1.0
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("proj.weight") or pn.endswith("w_down.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

    def _init_weights(self, module: nn.Module) -> None:
        """按 GPT-2 惯例初始化权重（std=0.02），与 core.GPT 对齐。"""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: Tensor,
        opt_pos: Tensor,
        decide_pos: Tensor,
        key_mask: Tensor,
    ) -> Tensor:
        """前向：返回（已按当前温度施温的）选项 logits。

        训练态温度恒为 1.0；eval 态除以校准温度（argmax 不受影响，概率受影响）。

        Args:
            idx: token id，[B, T]。
            opt_pos: 各选项末尾位置，[B, K]（同 batch 内 K 一致）。
            decide_pos: 判定位置，[B]。
            key_mask: 键侧填充掩码，bool [B, T]（True=真实 token）。

        Returns:
            logits，[B, K]。
        """
        b, t = idx.shape
        x = self.tok_emb(idx)
        causal = torch.tril(torch.ones(t, t, device=idx.device, dtype=torch.bool))
        mask: Tensor = causal.unsqueeze(0).unsqueeze(0) & key_mask[:, None, None, :]
        for blk in self.blocks:
            x, _ = blk(x, mask=mask, kv_cache=None)
        x = self.norm(x)
        batch_idx = torch.arange(b, device=idx.device)
        h_decide: Tensor = x[batch_idx, decide_pos]  # [B, D]
        h_opts: Tensor = x[batch_idx.unsqueeze(1), opt_pos]  # [B, K, D]
        logits: Tensor = self.pointer(h_decide, h_opts)
        if not self.training and self.temperature != 1.0:
            logits = logits / self.temperature
        return logits

    def num_params(self, non_embedding: bool = True) -> int:
        """统计参数量。

        Args:
            non_embedding: 是否排除词嵌入。

        Returns:
            参数个数。
        """
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel()
        return n
