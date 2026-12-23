"""状态、技能和场景特征共用的 FP32 归一化。"""

import torch


def normalize_values(values, divisor, *, lower=None, upper=None):
    """所有特征共用 FP32 截断与除法，不将已损失精度的原料静默转型。"""
    if values.dtype != torch.float32 or (
        isinstance(divisor, torch.Tensor) and divisor.dtype != torch.float32
    ):
        raise ValueError("normalization values and divisors must be FP32")
    if lower is not None or upper is not None:
        values = values.clamp(min=lower, max=upper)
    return values / divisor
