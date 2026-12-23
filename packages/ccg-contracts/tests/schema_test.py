"""状态布局与场景窗口的字段校验。"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import pytest
from ccg_contracts.schema import SceneWindowSchema

from tests.training._causal_fixtures import make_state_layout


def test_scene_window_schema_resolves_indices_once_and_reports_missing_fields():
    schema = SceneWindowSchema.from_feature_keys(
        context_key="test_window", scene_type_id=7,
        feature_keys=("targetable", "duration_seconds", "start_offset_seconds", "end_offset_seconds"),
    )
    assert schema.start_offset_index == 2
    assert schema.end_offset_index == 3
    assert schema.duration_index == 1
    with pytest.raises(ValueError, match="missing required feature keys: duration_seconds"):
        SceneWindowSchema.from_feature_keys(
            context_key="broken_window", scene_type_id=7,
            feature_keys=("start_offset_seconds", "end_offset_seconds"),
        )


def test_layout_dimensions_follow_saved_columns_and_action_order():
    layout = make_state_layout()
    assert (layout.base_state_dim, layout.skill_state_dim, layout.state_dim) == (2, 18, 20)
    assert layout.request_time_index == 1
    assert layout.availability_indices == (2, 5, 8, 11, 14, 17)
    assert layout.group_slices == {"player_state": slice(0, 2), "skill_state": slice(2, 20)}
    with pytest.raises(ValueError, match="feature order"):
        replace(layout, action_keys=tuple(reversed(layout.action_keys)))
    with pytest.raises(ValueError, match="unique"):
        replace(layout, action_keys=("ice", "ice", "wait"))


def test_restored_group_records_are_revalidated_at_parent_layout_boundary():
    layout = deepcopy(make_state_layout())
    object.__setattr__(layout.groups[0], "encoding", "unrecognized")
    with pytest.raises(ValueError, match="unknown state encoding"):
        replace(layout)
