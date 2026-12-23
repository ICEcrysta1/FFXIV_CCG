"""将已验证的精度配置解析为 PyTorch 张量类型。"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from ccg_config.precision import MODEL_DTYPES, load_precision_config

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


def model_dtype(precision: object, *, field_name: str = "precision") -> torch.dtype:
    """根据已规范化的模型精度解析参数和 autocast 使用的 dtype。"""
    if not isinstance(precision, str) or precision not in MODEL_DTYPES:
        raise ValueError(f"unsupported {field_name}: {precision!r}")
    from .backend import torch

    return getattr(torch, MODEL_DTYPES[precision])


def checkpoint_parameter_dtype(checkpoint: Mapping[str, object]) -> torch.dtype | None:
    """允许旧权重缺少参数精度，显式覆盖计算精度时仍需校验已保存的值。"""
    if "training_parameter_precision" not in checkpoint:
        return None
    return model_dtype(checkpoint["training_parameter_precision"], field_name="checkpoint training_parameter_precision")
