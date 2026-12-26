"""FFLogs 整场日志的转换流程测试。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from ccg_contracts.game import load_project_config
from ccg_fflogs_convert import pipeline
from ccg_fflogs_convert.pipeline import convert_report_payload


def test_convert_report_payload_keeps_one_complete_fight_even_with_long_downtime(cs_backend, cs_skill_book):
    raw_payload = {
        "report_code": "demo_report",
        "fight_id": 17,
        "events": [
            {
                "type": "cast",
                "sourceID": 10,
                "timestamp": 1000,
                "abilityGameID": 152,
                "ability": {"name": "爆炎"},
                "sourceResources": {"x": 0.0, "y": 0.0},
            },
            {
                "type": "cast",
                "sourceID": 10,
                "timestamp": 121000,
                "abilityGameID": 16507,
                "ability": {"name": "异言"},
                "sourceResources": {"x": 0.0, "y": 0.0},
            },
        ],
    }

    payload, ignored = convert_report_payload(
        raw_payload,
        job_tag=cs_backend.job_tag,
        project_config=load_project_config(job_tag="black_mage"),
        skill_book=cs_skill_book,
        source_id=10,
        encounter_name="Futures Rewritten (Ultimate)",
        report_code="demo_report",
        player_name="Tester",
        generated_at="2026-07-02T00:00:00+00:00",
    )

    assert ignored == {}
    assert payload is not None
    assert payload["fight_id"] == "demo_report_fight17"
    assert payload["num_actions"] == 2
    assert [action["action_key"] for action in payload["actions"]] == ["fire_iii", "xenoglossy"]
    assert any(
        token[3] == 0.0
        for token in payload["scene_context"]["targetable_window_context"]["tokens"]
    )


@pytest.mark.parametrize("fails", [False, True])
def test_replay_creates_one_complete_queue_only_for_a_nonempty_fight(monkeypatch, fails):
    closed = []
    backend = SimpleNamespace(close=lambda: closed.append(True))

    def create_backend(**kwargs):
        assert kwargs == {"max_history": None, "actual_base_gcd": 2.46, "fight_remaining": 10.0}
        return backend

    def replay(queue, _fight):
        assert queue is backend
        if fails:
            raise ValueError("conversion failed")
        return {"converted": True}

    options = {
        "engine": SimpleNamespace(job_tag="black_mage", create_backend=create_backend),
        "source_id": 2, "encounter_name": None, "report_code": "demo", "player_name": "Tester", "generated_at": "",
    }
    monkeypatch.setattr(pipeline, "build_training_samples", replay)
    assert pipeline.convert_report_to_training_payload({"events": []}, **options) == (None, {})
    assert not closed
    fight = {"gcd_time": 2.46, "duration": 10.0}
    monkeypatch.setattr(pipeline, "convert_report_payload", lambda *_args, **_kwargs: (fight, {}))
    if fails:
        with pytest.raises(ValueError, match="conversion failed"):
            pipeline.convert_report_to_training_payload({}, **options)
    else:
        assert pipeline.convert_report_to_training_payload({}, **options) == ({"converted": True}, {})
    assert closed == [True]
