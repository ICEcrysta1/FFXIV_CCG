"""冻结技能表和基础状态的读取与组装。"""

from __future__ import annotations

from copy import deepcopy

import pytest
from ccg_data.encoding.state_features import assemble_state_inputs, read_state_tokens
from ccg_fixtures.model import make_state_layout
from ccg_kernels.pytorch.backend import torch


def _context(layout, *, tokens=True):
    return {
        **{group.feature_keys_field: list(group.feature_keys) for group in layout.groups},
        "tokens": [{"player_state": [None, 600.004], "skill_state": [0, 1, 30, 1, 2, 0, 0, 0, 90, 1, 1, 0, 0, 2, 30, 1, 2, 0]}] if tokens else [],
    }


def test_reader_preserves_fp32_base_null_and_absolute_skill_state():
    layout = make_state_layout()
    context = _context(layout)
    original = deepcopy(context)
    raw = read_state_tokens(context, layout)
    assert raw.base_values.dtype == torch.float32
    assert raw.base_values.tolist() == [[0.0, 600.0040283203125]]
    assert raw.base_null_mask.tolist() == [[True, False]]
    assert raw.skill_state.dtype == torch.float32
    assert raw.skill_state.tolist() == [[0, 1, 30, 1, 2, 0, 0, 0, 90, 1, 1, 0, 0, 2, 30, 1, 2, 0]]
    assert context == original
    empty = read_state_tokens(_context(layout, tokens=False), layout)
    assert empty.base_values.shape == (0, 2)
    assert empty.skill_state.shape == (0, 18)


@pytest.mark.parametrize("index,bad", [
    *((0, value) for value in (None, True, "1", .5, -1, 2, float("nan"), float("inf"))),
    (1, .5), (1, -1), (2, -1), (2, float("inf")), (2, 1e40),
    (15, 1.00000001), (16, 1.00000001),
])
def test_reader_rejects_invalid_skill_state(index, bad):
    layout = make_state_layout()
    context = _context(layout)
    context["tokens"][0]["skill_state"][index] = bad
    with pytest.raises(ValueError, match="skill"):
        read_state_tokens(context, layout)


@pytest.mark.parametrize("bad", [None, "600", float("nan"), float("inf"), 1e40])
def test_reader_rejects_missing_or_nonfinite_request_time(bad):
    layout = make_state_layout()
    context = _context(layout)
    context["tokens"][0]["player_state"][1] = bad
    with pytest.raises(ValueError):
        read_state_tokens(context, layout)


def test_reader_rejects_same_width_reordered_keys_and_missing_table():
    layout = make_state_layout()
    context = _context(layout)
    context["skill_state_feature_keys"].reverse()
    with pytest.raises(ValueError, match="feature keys"):
        read_state_tokens(context, layout)
    context = _context(layout)
    del context["tokens"][0]["skill_state"]
    with pytest.raises(ValueError, match="width"):
        read_state_tokens(context, layout)


def test_assembly_keeps_base_values_and_masks_skill_state_padding():
    layout = make_state_layout()
    values = torch.tensor([[[0.2, -0.5], [9.0, -1.0]]])
    skill_state = torch.tensor([[[1, 1, 0, 0, 0, .5] * 3, [1, 1, 0, 1, 1, 0] * 3]], dtype=torch.float32)
    result = assemble_state_inputs(values, skill_state, torch.tensor([[True, False]]), layout)
    torch.testing.assert_close(result[0, 0, :2], values[0, 0], rtol=0, atol=0)
    assert result[0, 0, 2:].tolist() == [1, 1, 0, 0, 0, .5] * 3
    assert not result[0, 1].any()
