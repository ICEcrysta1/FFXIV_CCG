"""回放动作概率截断回归。"""

import torch
from ccg_kernels.sampling.top_p import apply_top_p


def test_top_p_keeps_minimum_probability_nucleus():
    probabilities = torch.tensor([0.5, 0.3, 0.2, 0.0])
    descending_order = torch.argsort(probabilities, descending=True)

    filtered = apply_top_p(probabilities, descending_order, 0.75)

    assert torch.allclose(filtered, torch.tensor([0.625, 0.375, 0.0, 0.0]))
    assert apply_top_p(probabilities, descending_order, 1.0) is probabilities


def test_batched_top_p_preserves_sampled_action_and_its_gradient():
    probabilities = torch.tensor([[0.2, 0.7, 0.1], [0.8, 0.2, 0.0]], requires_grad=True)
    order = probabilities.argsort(dim=-1, descending=True)
    filtered = apply_top_p(probabilities, order, 0.5, selected_indices=torch.tensor([2, 0]))
    torch.testing.assert_close(filtered, torch.tensor([[0.0, 0.875, 0.125], [1.0, 0.0, 0.0]]))
    filtered[0, 2].backward()
    torch.testing.assert_close(probabilities.grad[0], torch.tensor([0.0, -0.15625, 1.09375]))
