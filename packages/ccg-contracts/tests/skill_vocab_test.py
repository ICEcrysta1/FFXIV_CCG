"""技能词表的映射与恢复校验。"""

from __future__ import annotations

import pytest
from ccg_contracts.skill_vocab import SkillVocab


@pytest.mark.parametrize("entries", [
    [], [(1, 0)], [(1, 1), (2, 1)], [(1, 1), (1, 2)], [(1, 1), (2, 3)],
    [(True, 1)], [(1, True)], [("1", 1)], [(1, 1.0)], [(1,)],
])
def test_full_skill_vocab_rejects_ambiguous_or_incomplete_rows(entries):
    with pytest.raises(ValueError, match="skill vocab"):
        SkillVocab.from_entries(entries)


@pytest.mark.parametrize("field,value", [("size", 99), ("padding_vocab_id", 1), ("size", True)])
def test_full_skill_vocab_rejects_inconsistent_metadata(field, value):
    payload = SkillVocab.from_entries([(152, 1), (900001, 2), (0, 3)]).to_dict()
    payload[field] = value
    with pytest.raises(ValueError, match="skill vocab"):
        SkillVocab.from_dict(payload)


def test_full_skill_vocab_compares_mapping_instead_of_entry_order():
    vocab = SkillVocab.from_entries([(152, 1), (900001, 2), (0, 3)])
    vocab.assert_matches([(0, 3), (900001, 2), (152, 1)], context="test")
    with pytest.raises(ValueError, match="raw_skill_id=152.*expected vocab_id=1.*actual vocab_id=2"):
        vocab.assert_matches([(152, 2), (900001, 1), (0, 3)], context="test")
