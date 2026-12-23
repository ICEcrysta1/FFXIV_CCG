"""ONNX 部署验收样本的无损 NPZ 编码。"""

from __future__ import annotations

import numpy as np
from ccg_kernels.pytorch.backend import torch

GOLDEN_FORMAT = "deterministic-npz-v2"
GOLDEN_NATIVE_ENCODING = "native-numpy"
GOLDEN_BF16_ENCODING = "uint16-little-endian-bfloat16-bits"


def tensor_to_golden_array(tensor: torch.Tensor) -> np.ndarray:
    """把 Tensor 编码为确定性 NPZ 数组；BF16 以原始 16-bit 位模式保存。"""
    value = tensor.detach().cpu().contiguous()
    if value.dtype == torch.bfloat16:
        return value.view(torch.uint16).numpy()
    return value.numpy()


def golden_encoding(precision: str) -> str:
    """返回 manifest 中声明的浮点 Tensor 存储编码。"""
    return GOLDEN_BF16_ENCODING if precision == "bf16" else GOLDEN_NATIVE_ENCODING
