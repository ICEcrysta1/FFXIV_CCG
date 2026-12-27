"""策略模型的分层参数精度，前向计算由 autocast 单独控制。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from ccg_contracts.precision import PRECISION_FLOAT32, checkpoint_parameter_precision
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.precision import model_dtype

if TYPE_CHECKING:
    from .model import CausalPolicyModel


def checkpoint_parameter_dtype(checkpoint: Mapping[str, object], *, precision: str) -> torch.dtype:
    """同训练计算精度时保留其 FP32 权重设置。"""
    requested = model_dtype(precision)
    saved = checkpoint_parameter_precision(checkpoint)
    if saved == PRECISION_FLOAT32 and checkpoint.get("training_precision", precision) == precision:
        return torch.float32
    return requested


def set_parameter_dtype(model: CausalPolicyModel, dtype: torch.dtype) -> None:
    """只转换主干和输出头，输入投影与 mHC 系数始终保留 FP32。"""
    for name, module in model.encoder.named_children():
        if name != "residual_mix":
            module.to(dtype=dtype)
    model.output_head.to(dtype=dtype)
