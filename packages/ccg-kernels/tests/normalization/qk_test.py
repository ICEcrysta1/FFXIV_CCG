"""Q/K 归一化的数值与梯度回归。"""

import pytest
import torch
from ccg_kernels.normalization.qk import normalize_qk


@pytest.mark.parametrize("scale", (1.2, 0.9))
def test_qk_rmsnorm_matches_independent_formula_and_gradients_at_small_norms(scale):
    """零向量、极小向量与不同 head 幅度都遵循 epsilon 公式，并保持有限梯度。"""
    torch.manual_seed(819)
    raw_query = torch.randn(1, 4, 3, 8, dtype=torch.float32)
    raw_key = torch.randn(1, 2, 3, 8, dtype=torch.float32)
    raw_query[:, 0] = 0
    raw_query[:, 1] *= 1e-10
    raw_query[:, 2] *= 1e4
    raw_key[:, 0] *= 1e-10
    actual_inputs = tuple(tensor.clone().requires_grad_(True) for tensor in (raw_query, raw_key))
    reference_inputs = tuple(tensor.clone().requires_grad_(True) for tensor in (raw_query, raw_key))
    actual = normalize_qk(*actual_inputs, scale=scale)
    epsilon = torch.finfo(torch.float32).eps
    reference = tuple(
        tensor * scale / (tensor.square().mean(-1, keepdim=True) + epsilon).sqrt()
        for tensor in reference_inputs
    )
    for left, right in zip(actual, reference):
        assert torch.isfinite(left).all()
        torch.testing.assert_close(left, right, rtol=2e-6, atol=2e-6)
    assert torch.count_nonzero(actual[0][:, 0]) == 0
    # epsilon 会衰减极小向量，不把所有 head 无条件顶到固定 RMS。
    assert (actual[0][:, 1].square().mean(-1).sqrt() < scale / 10).all()
    targets = tuple(torch.randn_like(tensor) for tensor in actual)
    actual_grad = torch.autograd.grad(sum((value * target).sum() for value, target in zip(actual, targets)), actual_inputs)
    reference_grad = torch.autograd.grad(sum((value * target).sum() for value, target in zip(reference, targets)), reference_inputs)
    for left, right in zip(actual_grad, reference_grad):
        assert torch.isfinite(left).all()
        torch.testing.assert_close(left, right, rtol=2e-6, atol=2e-6)
