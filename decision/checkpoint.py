"""checkpoint 收口：decision 模块的权重读写与版本指纹的唯一入口。"""

from __future__ import annotations

import os
import subprocess
from typing import Any

import torch

from core.utils import ensure_dir, file_md5


def git_hash() -> str | None:
    """返回当前 git commit 短 hash，非 git 环境返回 None。

    Returns:
        短 hash 字符串或 None。
    """
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def save_checkpoint(path: str, model: torch.nn.Module, cfg: dict[str, Any]) -> None:
    """保存决策模型 checkpoint（权重 + 配置 + 温度 + 指纹）。

    温度从 model.temperature 读取（唯一落点），不进 state_dict，单独持久化。

    Args:
        path: 输出路径（decision/checkpoints/best.pt）。
        model: DecisionModel（须带 temperature 属性）。
        cfg: decision 模块完整配置。
    """
    tokenizer_path = cfg.get("tokenizer", {}).get("path")
    assert isinstance(tokenizer_path, str) or tokenizer_path is None, "tokenizer.path 配置错误"
    temperature = float(getattr(model, "temperature", 1.0))
    payload = {
        "model": model.state_dict(),
        "config": cfg,
        "temperature": temperature,
        "fingerprint": {
            "git": git_hash(),
            "tokenizer_md5": file_md5(tokenizer_path),
        },
    }
    ensure_dir(os.path.dirname(path) or ".")
    torch.save(payload, path)


def load_checkpoint(path: str, device: torch.device | str = "cpu", tokenizer: Any = None) -> tuple[dict[str, Any], Any]:
    """加载 checkpoint 并还原模型实例（按存档内配置重建，温度回填到 model.temperature）。

    Args:
        path: checkpoint 路径。
        device: 加载目标设备。
        tokenizer: 可选分词器；传入时断言其词表与 checkpoint 配套。

    Returns:
        (配置字典, 已加载权重的 DecisionModel)。

    Raises:
        FileNotFoundError: 文件不存在。
    """
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    from decision.model import DecisionModel

    payload: dict[str, Any] = torch.load(path, map_location=device, weights_only=False)
    cfg = payload["config"]
    model_cfg = cfg["model"]
    # 词表大小从嵌入权重反推，避免依赖运行时配置。
    vocab_size = int(payload["model"]["tok_emb.weight"].shape[0])
    model = DecisionModel(
        vocab_size=vocab_size,
        n_layer=int(model_cfg["n_layer"]),
        n_head=int(model_cfg["n_head"]),
        n_embd=int(model_cfg["n_embd"]),
        seq_len=int(model_cfg["seq_len"]),
        dropout=0.0,
        head_dim=int(model_cfg["head_dim"]),
    )
    model.load_state_dict(payload["model"])
    model.temperature = float(payload["temperature"])
    if tokenizer is not None:
        # 词表口径闸门：分词器与模型不配套时立刻报错，不让下游静默出错。
        assert tokenizer.vocab_size == model.tok_emb.num_embeddings, (
            f"分词器词表 {tokenizer.vocab_size} 与 checkpoint 词表 {model.tok_emb.num_embeddings} 不一致"
        )
    model.to(device)
    model.eval()
    return cfg, model
