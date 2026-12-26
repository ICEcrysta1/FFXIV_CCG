import pytest
from ccg_contracts.game import SkillBook, load_project_config
from ccg_contracts.policy_actions import OGCD_WAIT_ACTION_KEY


def test_value_preference_loads_values_from_job_yaml():
    config = load_project_config(job_tag="machinist")
    skills = SkillBook.from_project_config(config)
    wait = next(action for action in config.policy_actions if action.key == OGCD_WAIT_ACTION_KEY)

    assert skills.get("full_metal_field").value == pytest.approx(2.0)
    assert skills.get("heated_split_shot").value == pytest.approx(1.0)
    assert wait.value == pytest.approx(1.0)
