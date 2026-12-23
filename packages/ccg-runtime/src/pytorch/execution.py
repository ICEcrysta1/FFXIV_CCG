"""跨训练、回放和模型分析复用的 PyTorch 运行时工具。"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext

import torch
from ccg_config.precision import model_dtype


def move_batch(
    batch: Mapping[str, object],
    device: torch.device,
    *,
    non_blocking: bool = False,
) -> dict[str, object]:
    """把 batch 中的 tensor 移到目标设备，保留非 tensor 元数据。"""
    return {
        key: value.to(device, non_blocking=non_blocking)
        if isinstance(value, torch.Tensor)
        else value
        for key, value in batch.items()
    }


def autocast_context(device: torch.device, precision: str):
    """按统一精度配置创建前向 autocast 上下文。"""
    dtype = model_dtype(precision)
    if dtype == torch.float32:
        return nullcontext()
    if device.type != "cuda":
        raise ValueError(f"precision {precision} requires a CUDA device")
    return torch.autocast(device_type=device.type, dtype=dtype)
