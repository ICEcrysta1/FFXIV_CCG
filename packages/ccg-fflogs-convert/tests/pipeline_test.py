"""FFLogs 整场日志的转换流程测试。"""

from __future__ import annotations

from ccg_fflogs_convert.pipeline import convert_report_payload
from ccg_fflogs_convert.utils import load_job_project_config


def test_convert_report_payload_uses_runtime_instant_cast_for_movement(cs_backend, cs_skill_book):
    raw_payload = {
        "report_code": "demo_report",
        "fight_id": 19,
        "events": [
            {
                "type": "cast",
                "sourceID": 10,
                "timestamp": 1000,
                "abilityGameID": 7421,
                "ability": {"name": "三连咏唱"},
                "sourceResources": {"x": 0.0, "y": 0.0},
            },
            {
                "type": "cast",
                "sourceID": 10,
                "timestamp": 2000,
                "abilityGameID": 154,
                "ability": {"name": "冰封"},
                "sourceResources": {"x": 0.0, "y": 0.0},
            },
            {
                "type": "cast",
                "sourceID": 10,
                "timestamp": 3000,
                "abilityGameID": 3576,
                "ability": {"name": "冰澈"},
                "sourceResources": {"x": 4.5, "y": 0.0},
            },
        ],
    }

    payload, ignored = convert_report_payload(
        raw_payload,
        job_tag=cs_backend.job_tag,
        project_config=load_job_project_config("black_mage"),
        skill_book=cs_skill_book,
        source_id=10,
        encounter_name="Demo",
        report_code="demo_report",
        player_name="Tester",
        generated_at="2026-07-05T00:00:00+00:00",
    )

    assert ignored == {}
    assert payload is not None
    assert payload["scene_context"]["forced_movement_context"]["tokens"] == []
    assert payload["actions"][2]["moved"] is True
    assert payload["actions"][2]["forced_move"] is False
    assert payload["actions"][2]["instant_move"] is True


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
        project_config=load_job_project_config("black_mage"),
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
