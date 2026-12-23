"""固定动作顺序与技能词表的对应关系。"""

from __future__ import annotations

from dataclasses import replace

import pytest
from ccg_contracts.action_space import ActionSpace
from ccg_contracts.game import load_project_config
from ccg_contracts.skill_vocab import SkillVocab


@pytest.mark.parametrize("job_tag", ["black_mage", "machinist"])
def test_output_space_is_sorted_enabled_and_excludes_padding(job_tag):
    config = load_project_config(job_tag=job_tag)
    vocab = SkillVocab.build_from_config(config)
    space = ActionSpace.from_config(config, skill_vocab=vocab)
    enabled = {skill.key: skill for skill in (*config.system.skills, *config.job.skills) if skill.enabled}
    assert space.action_keys == tuple(sorted(space.action_keys))
    assert set(space.action_keys) == set(enabled) | {"ogcd_wait"}
    assert len(set(space.action_to_vocab_id)) == len(space.action_keys)
    assert all(row > 0 for row in space.action_to_vocab_id)
    assert space.action_is_gcd[space.action_keys.index("ogcd_wait")] is False
    assert space.action_to_vocab_id[space.action_keys.index("ogcd_wait")] == vocab.require_lookup(0, context="wait")
    for key, row in zip(space.action_keys, space.action_to_vocab_id):
        if key in enabled:
            assert vocab.reverse_lookup(row) == enabled[key].game_id
            assert space.action_is_gcd[space.action_keys.index(key)] is (enabled[key].kind.value == "gcd")


def test_disabled_skill_remains_input_vocabulary_but_is_never_an_output_action():
    config = load_project_config(job_tag="black_mage")
    selected = next(skill for skill in config.job.skills if skill.enabled)
    job = replace(config.job, skills=tuple(replace(skill, enabled=False) if skill.key == selected.key else skill for skill in config.job.skills))
    modified = replace(config, job=job)
    vocab = SkillVocab.build_from_config(modified)
    assert vocab.lookup(selected.game_id) > 0
    assert selected.key not in ActionSpace.from_config(modified, skill_vocab=vocab).action_keys
