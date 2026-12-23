import pytest
from ccg_contracts.policy_actions import load_skill_values


def test_value_preference_loads_values_from_job_yaml():
    values = load_skill_values("machinist")

    assert values["full_metal_field"] == pytest.approx(2.0)
    assert values["heated_split_shot"] == pytest.approx(1.0)
    assert values["ogcd_wait"] == pytest.approx(1.0)
