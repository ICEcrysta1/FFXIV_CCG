"""训练、模型推理和分析共用的 PyTorch 设备与精度工具。"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from contextlib import contextmanager

import torch
from ccg_contracts.precision import (
    PRECISION_BF16,
    PRECISION_FLOAT32,
    require_model_precision,
)

from .precision import model_dtype

logger = logging.getLogger(__name__)


def preferred_torch_device() -> torch.device:
    """固定当前 CUDA 设备，无法初始化 CUDA 时回落 CPU。"""
    if torch.cuda.is_available():
        try:
            return torch.device("cuda", torch.cuda.current_device())
        except RuntimeError:
            logger.warning("CUDA 设备无法初始化，改用 CPU", exc_info=True)
    return torch.device("cpu")


def inference_precision(device: torch.device, requested: str) -> str:
    """CPU 使用 FP32，CUDA 设备缺少原生 BF16 时在同设备使用 FP32。"""
    precision = require_model_precision(requested)
    if device.type != "cuda":
        return PRECISION_FLOAT32
    if precision == PRECISION_BF16:
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                return PRECISION_FLOAT32
    return precision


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
    """按指定设备与精度执行前向。"""
    dtype = model_dtype(precision)
    enabled = dtype != torch.float32
    if enabled and device.type != "cuda":
        raise ValueError(f"precision {precision} requires a CUDA device")
    if device.type == "cuda" and device.index is not None and torch.cuda.current_device() != device.index:
        return _cuda_autocast_context(device, dtype=dtype, enabled=enabled)
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=enabled)


@contextmanager
def _cuda_autocast_context(device: torch.device, *, dtype: torch.dtype, enabled: bool):
    # Triton 在发射 kernel 时使用调用线程当前设备的 stream。
    with torch.cuda.device(device), torch.autocast(device_type="cuda", dtype=dtype, enabled=enabled):
        yield
