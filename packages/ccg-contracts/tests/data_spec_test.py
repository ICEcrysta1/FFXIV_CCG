"""模型输入规格与动作维度校验。"""

from __future__ import annotations

import pytest
from ccg_contracts.data_spec import DataSpec


@pytest.mark.parametrize("rows", [(0, 2), (1, 1), (1,)])
def test_data_spec_rejects_invalid_shared_vocabulary_mapping(rows):
    with pytest.raises(ValueError):
        DataSpec(job_tag="test", num_actions=2, base_state_dim=2, state_dim=(2) + 6 * (2), scene_dim=3,
                 skill_feature_dim=1, num_scene_types=1, action_keys=("a", "b"),
                 skill_feature_names=("kind",), action_to_vocab_id=rows, action_is_gcd=(True, False))


@pytest.mark.parametrize("flags", [(), (True,), (True, 0)])
def test_data_spec_rejects_missing_or_nonboolean_action_kinds(flags):
    with pytest.raises(ValueError, match="action_is_gcd"):
        DataSpec(job_tag="test", num_actions=2, base_state_dim=2, state_dim=(2) + 6 * (2), scene_dim=3,
                 skill_feature_dim=1, num_scene_types=1, action_keys=("a", "b"),
                 skill_feature_names=("kind",), action_to_vocab_id=(1, 2), action_is_gcd=flags)


def test_data_spec_from_dict_and_mismatch_error():
    payload = {
        "job_tag": "black_mage",
        "num_actions": 2,
        "base_state_dim": 3,
        "state_dim": 7,
        "scene_dim": 1,
        "skill_feature_dim": 4,
        "num_scene_types": 1,
        "action_keys": ["fire_iii", "fire_iv"],
        "action_to_vocab_id": [1, 2],
        "action_is_gcd": [True, True],
        "skill_feature_names": ["potency", "cast_time.seconds", "gcd_window.seconds", "value"],
    }
    spec = DataSpec.from_dict(payload)
    assert spec.action_keys == ("fire_iii", "fire_iv")
    assert spec.skill_feature_names[-1] == "value"

    other = DataSpec.from_dict({**payload, "state_dim": 8})
    with pytest.raises(ValueError, match=r"training data spec mismatch: state_dim: 7 != 8"):
        spec.assert_compatible_with(other)
