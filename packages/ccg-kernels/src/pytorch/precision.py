"""将已验证的精度配置解析为 PyTorch 张量类型。"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from ccg_contracts.precision import (
    MODEL_DTYPES,
    load_precision_config,
    require_model_precision,
)

if TYPE_CHECKING:
    import torch


class TensorDtypes(NamedTuple):
    int_dtype: torch.dtype
    index_dtype: torch.dtype
    float_dtype: torch.dtype


def load_tensor_dtypes(path: Path | None = None) -> TensorDtypes:
    config = load_precision_config(path)
    from .backend import torch

    return TensorDtypes(
        getattr(torch, config.int_dtype),
        getattr(torch, config.index_dtype),
        getattr(torch, config.float_dtype),
    )


def model_dtype(precision: object) -> torch.dtype:
    """根据已规范化的模型精度解析参数和 autocast 使用的 dtype。"""
    name = require_model_precision(precision)
    from .backend import torch

    return getattr(torch, MODEL_DTYPES[name])


def require_native_bf16() -> None:
    from .backend import torch

    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("current CUDA device does not support native BF16")
