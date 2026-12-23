"""验证事件中的技能、友方归属和目标可选状态。"""

import pytest
from ccg_fflogs_download.contracts import events as event_contract
from ccg_fflogs_download.contracts import report


def test_analysis_events_reject_flat_ability(analysis_meta):
    payload = report._build_download_payload(analysis_meta, analysis_meta.fights[0], 1)
    with pytest.raises(ValueError, match="嵌套 ability"):
        event_contract._attach_analysis_events(payload, [{"type": "cast", "abilityGameID": 3577}])
    assert payload["events_complete"] is False


def test_events_keep_incoming_buffs_and_targetability(analysis_meta):
    payload = report._build_download_payload(analysis_meta, analysis_meta.fights[0], 1)
    events = [
        {"timestamp": 5000, "type": "applybuff", "fight": 33, "sourceID": 3, "targetID": 1,
         "ability": {"guid": 1000048, "name": "Well Fed", "type": 32, "abilityIcon": "food.png"}},
        {"timestamp": 5100, "type": "targetabilityupdate", "fight": 33,
         "sourceID": 2, "targetID": 2, "targetable": 0},
    ]
    event_contract._attach_analysis_events(payload, events)
    buff, targetability = payload["events"]
    assert buff["abilityGameID"] == 1000048
    assert buff["sourceIsFriendly"] is True
    assert buff["targetIsFriendly"] is True
    assert targetability["targetable"] == 0
