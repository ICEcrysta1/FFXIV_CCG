"""相对基线优势和低方差保护。"""

import torch
from ccg_kernels.losses.grpo import compute_baseline_relative_advantages


def test_baseline_relative_advantages_preserve_greedy_zero_point():
    advantages = compute_baseline_relative_advantages(((-1.0, -2.0), (1.0, -1.0)))

    assert torch.all(advantages[0] < 0)
    assert advantages[1][0] > 0
    assert advantages[1][1] < 0


def test_baseline_relative_advantages_protect_low_variance_scale():
    advantages = compute_baseline_relative_advantages(
        ((1.0, 1.001, 0.999, 1.002), (-1.0, -1.001, -0.999, -1.002))
    )

    assert torch.isfinite(torch.cat(advantages)).all()
    assert torch.all(advantages[0] > 0)
    assert torch.all(advantages[1] < 0)
    assert float(torch.cat(advantages).abs().max()) <= 5.0


def test_baseline_relative_advantages_protect_identical_nonzero_group():
    advantages = compute_baseline_relative_advantages(((2.0, 2.0, 2.0, 2.0),))

    assert torch.equal(advantages[0], torch.full((4,), 5.0))
