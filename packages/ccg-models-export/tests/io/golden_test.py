"""验证部署验收样本的位级编码和可复现性。"""

from __future__ import annotations

import numpy as np
import pytest
from ccg_kernels.pytorch.backend import torch
from ccg_models_export.io.artifacts import write_deterministic_npz
from ccg_models_export.io.golden import (
    tensor_to_golden_array,
)
from ccg_models_export.runtime.precision import onnx_torch_dtype


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_bf16_golden_npz_is_byte_reproducible(tmp_path):
    if not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA device does not support BF16")
    source = torch.tensor(
        [1.0, -2.5, 0.0, float("inf")],
        dtype=torch.bfloat16,
        device="cuda",
    )
    arrays = {"raw_logits": tensor_to_golden_array(source)}
    first = tmp_path / "first.npz"
    second = tmp_path / "second.npz"

    write_deterministic_npz(first, arrays)
    write_deterministic_npz(second, arrays)

    assert first.read_bytes() == second.read_bytes()
    with np.load(first) as payload:
        encoded = payload["raw_logits"]
    restored = torch.from_numpy(encoded.copy()).view(torch.bfloat16)
    assert encoded.dtype == np.uint16
    assert torch.equal(restored, source.cpu())


def test_bf16_golden_uses_exact_uint16_bit_encoding():
    source = torch.tensor([1.0, -2.5, 0.0], dtype=torch.bfloat16)

    encoded = tensor_to_golden_array(source)
    restored = torch.from_numpy(encoded.copy()).view(torch.bfloat16)

    assert encoded.dtype == np.uint16
    assert torch.equal(restored, source)
    assert onnx_torch_dtype("tensor(bfloat16)") == torch.bfloat16
