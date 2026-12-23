"""上下文字段的张量类型解析和形状校验。"""

import torch
from ccg_contracts.context_fields import TensorField


def tensor_dtype(field: TensorField, *, float_dtype=None, index_dtype=None):
    """按上下文字段的类型和当前执行精度选择张量类型。"""
    if field.dtype == "float":
        return float_dtype if float_dtype is not None else torch.float32
    if field.dtype == "index":
        return index_dtype if index_dtype is not None else torch.int64
    return torch.float32 if field.dtype == "float32" else torch.bool


def validate_tensor(field: TensorField, value, dimensions, *, float_dtype=None, index_dtype=None, stage=None) -> None:
    """只检查结构，不读取设备标量；有限值检查留在 CPU 原料边界。"""
    shape = field.resolve_shape(dimensions, stage=stage)
    if not isinstance(value, torch.Tensor) or value.ndim != len(shape):
        raise ValueError(f"{field.name} must have shape {shape}")
    if any(isinstance(size, int) and value.shape[index] != size for index, size in enumerate(shape)):
        raise ValueError(f"{field.name} must have shape {shape}, got {tuple(value.shape)}")
    if field.dtype == "index" and index_dtype is None:
        valid_dtype = value.dtype in (torch.int32, torch.int64)
    else:
        valid_dtype = value.dtype == tensor_dtype(field, float_dtype=float_dtype, index_dtype=index_dtype)
    if not valid_dtype:
        raise ValueError(f"{field.name} has invalid dtype {value.dtype}")
