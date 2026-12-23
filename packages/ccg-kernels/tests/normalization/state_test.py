"""状态差分和重置掩码边界。"""

import pytest
import torch
from ccg_kernels.normalization.state import raw_state_delta


def test_state_delta_signed_values_and_field_reset():
    previous = torch.tensor([[5, 1, 2, 0]], dtype=torch.float32)
    previous_null = torch.tensor([[False, False, False, True]])
    current = torch.tensor([[3, 0, 99, 7]], dtype=torch.float32)
    nulls = torch.tensor([[False, False, True, False]])
    delta, reset = raw_state_delta(current, nulls, previous, previous_null)
    torch.testing.assert_close(delta, torch.tensor([[-2, -1, 0, 7]], dtype=torch.float32))
    assert reset.tolist() == [[False, False, False, True]]
    absolute, first_reset = raw_state_delta(current, nulls)
    torch.testing.assert_close(absolute, torch.tensor([[3, 0, 0, 7]], dtype=torch.float32))
    assert first_reset.tolist() == [[True, True, False, True]]


def test_raw_delta_requires_both_predecessor_fields():
    values = torch.zeros(2, 3)
    nulls = torch.zeros_like(values, dtype=torch.bool)
    with pytest.raises(ValueError, match="provided together"):
        raw_state_delta(values, nulls, values)
