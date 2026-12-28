"""策略模型的分层参数精度，前向计算由 autocast 单独控制。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ccg_kernels.pytorch.backend import torch

if TYPE_CHECKING:
    from .model import CausalPolicyModel


def set_parameter_dtype(model: CausalPolicyModel, dtype: torch.dtype) -> None:
    """只转换主干和输出头，输入投影与 mHC 系数始终保留 FP32。"""
    for name, module in model.encoder.named_children():
        if name != "residual_mix":
            module.to(dtype=dtype)
    model.output_head.to(dtype=dtype)
