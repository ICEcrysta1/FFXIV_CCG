"""FFLogs 动作提取、请求时刻还原与 GCD 估计测试。"""

from __future__ import annotations

import pytest
from ccg_contracts.game import SkillBook, load_project_config
from ccg_contracts.scene import SLIDECAST_WINDOW_SECONDS
from ccg_fflogs_convert.config import GcdDetectionConfig
from ccg_fflogs_convert.extraction.actions import (
    detect_gcd_from_logs,
    extract_gcd_cast_windows,
    extract_supported_actions,
)
from ccg_fixtures.scene import DEFAULT_BASE_GCD


def test_extract_supported_actions_resolves_action_keys_and_potion(cs_backend, cs_skill_book):
    raw_payload = {
        "events": [
            {
                "type": "cast",
                "sourceID": 10,
                "timestamp": 1000,
                "abilityGameID": 152,
                "ability": {"name": "爆炎"},
            },
            {
                "type": "cast", "sourceID": 10, "timestamp": 1100,
                "packetID": 7, "abilityGameID": 34603669,
            },
            {
                "type": "cast", "sourceID": 10, "timestamp": 1722,
                "packetID": 8, "abilityGameID": 3573,
            },
            {
                "type": "applybuff",
                "sourceID": 10,
                "timestamp": 1766,
                "packetID": 7, "extraAbilityGameID": 34603669,
                "abilityGameID": 1000049,
                "ability": {"name": "强化药"},
            },
            {
                "type": "cast",
                "sourceID": 10,
                "timestamp": 1800,
                "abilityGameID": 123456,
                "ability": {"name": "未知技能"},
            },
        ]
    }

    actions, ignored = extract_supported_actions(
        raw_payload,
        10,
        cs_skill_book,
        actual_base_gcd=DEFAULT_BASE_GCD,
        skill_table_base_gcd=DEFAULT_BASE_GCD,
        action_queue_window_seconds=0.5,
    )

    assert [action["action_key"] for action in actions] == ["fire_iii", "potion", "ley_lines"]
    assert [action["raw_event_index"] for action in actions] == [0, 1, 2]
    assert actions[1]["request_timestamp"] == 1.1
    assert actions[0]["skill_name"] == "爆炎"
    assert actions[1]["skill_name"] == "爆发药"
    assert ignored == {(123456, "未知技能"): 1}


def test_extract_supported_actions_includes_flare(cs_backend, cs_skill_book):
    raw_payload = {
        "events": [
            {
                "type": "cast",
                "sourceID": 10,
                "timestamp": 1000,
                "abilityGameID": 162,
                "ability": {"name": "鏍哥垎"},
            },
        ],
    }

    actions, ignored = extract_supported_actions(
        raw_payload,
        10,
        cs_skill_book,
        actual_base_gcd=DEFAULT_BASE_GCD,
        skill_table_base_gcd=DEFAULT_BASE_GCD,
        action_queue_window_seconds=0.5,
    )

    assert ignored == {}
    assert len(actions) == 1
    assert actions[0]["action_key"] == "flare"
    assert actions[0]["skill_id"] == 162


@pytest.mark.parametrize("gap", [2420, 2600])
def test_gcd_accepts_exact_minimum_samples_and_partial_last_bin(gap):
    config = GcdDetectionConfig(3577, (), 2.5, 4, 3, 1800, 2601, 10)
    events = [
        {"type": "begincast", "sourceID": 10, "timestamp": i * gap, "abilityGameID": 3577}
        for i in range(4)
    ]
    assert detect_gcd_from_logs(events, 10, gcd_detection=config) == gap / 1000


def test_detect_gcd_from_logs_uses_configured_probe_skill_and_haste_exclusions():
    gcd_detection = GcdDetectionConfig(
        probe_skill_game_id=999001,
        haste_excluded_buff_game_ids=(999777,),
        fallback_seconds=2.4,
        min_probe_casts=4,
        min_gap_samples=3,
        histogram_lower_ms=1800,
        histogram_upper_ms=2600,
        histogram_bin_width_ms=10,
    )
    events = [
        {"type": "cast", "sourceID": 10, "timestamp": 1000, "abilityGameID": 999001},
        {"type": "cast", "sourceID": 10, "timestamp": 3500, "abilityGameID": 999001},
        {"type": "applybuff", "sourceID": 10, "targetID": 10, "timestamp": 5600, "duration": 3000, "abilityGameID": 999777},
        {"type": "cast", "sourceID": 10, "timestamp": 6000, "abilityGameID": 999001},
        {"type": "cast", "sourceID": 10, "timestamp": 8100, "abilityGameID": 999001},
        {"type": "cast", "sourceID": 10, "timestamp": 10600, "abilityGameID": 999001},
        {"type": "cast", "sourceID": 10, "timestamp": 13100, "abilityGameID": 999001},
        {"type": "cast", "sourceID": 10, "timestamp": 15600, "abilityGameID": 999001},
        {"type": "cast", "sourceID": 10, "timestamp": 18100, "abilityGameID": 999001},
    ]

    assert detect_gcd_from_logs(events, 10, gcd_detection=gcd_detection) == DEFAULT_BASE_GCD


def test_detect_gcd_from_logs_unscales_black_mage_haste_window():
    gcd_detection = GcdDetectionConfig(
        probe_skill_game_id=3577,
        haste_excluded_buff_game_ids=(737,),
        fallback_seconds=DEFAULT_BASE_GCD,
        min_probe_casts=4,
        min_gap_samples=3,
        histogram_lower_ms=1800,
        histogram_upper_ms=2600,
        histogram_bin_width_ms=10,
    )
    events = [
        *[
            {"type": "cast", "sourceID": 10, "timestamp": timestamp, "abilityGameID": 3577}
            for timestamp in (1000, 3450, 5900, 8350)
        ],
        {
            "type": "applybuff",
            "sourceID": 10,
            "targetID": 10,
            "timestamp": 10000,
            "duration": 10000,
            "abilityGameID": 737,
        },
        *[
            {"type": "begincast", "sourceID": 10, "timestamp": timestamp, "abilityGameID": 3577}
            for timestamp in (11000, 13055, 15110, 17165)
        ],
    ]

    assert (
        detect_gcd_from_logs(
            events,
            10,
            gcd_detection=gcd_detection,
            haste_multiplier=0.85,
        )
        == 2.055 / 0.85
    )


def test_detect_gcd_from_logs_uses_probe_cast_duration_for_precise_base_gcd():
    gcd_detection = GcdDetectionConfig(
        probe_skill_game_id=3577,
        haste_excluded_buff_game_ids=(),
        fallback_seconds=DEFAULT_BASE_GCD,
        min_probe_casts=4,
        min_gap_samples=3,
        histogram_lower_ms=1800,
        histogram_upper_ms=2600,
        histogram_bin_width_ms=10,
        probe_skill_cast_time_seconds=2.0,
    )
    events = [
        {
            "type": "begincast",
            "sourceID": 10,
            "timestamp": timestamp,
            "abilityGameID": 3577,
            "duration": 1948,
        }
        for timestamp in (1000, 3450, 5900, 8350, 10800)
    ]

    assert detect_gcd_from_logs(
        events,
        10,
        gcd_detection=gcd_detection,
        skill_table_base_gcd=2.5,
    ) == 2.435


def test_actual_cast_windows_include_cancelled_begins_and_estimated_prepull():
    skills = SkillBook.from_project_config(load_project_config(job_tag="black_mage"))
    events = [{"type": "begincast", "sourceID": 7, "abilityGameID": 3577,
        "timestamp": t, "duration": duration} for t, duration in [(10000, 3000), (11000, 2000)]]
    actions = [{"skill_id": 152, "cast_timing_source": "prepull_estimated",
        "request_timestamp": 5.0, "actual_cast_seconds": 3.0},
        {"skill_id": 3577, "cast_timing_source": "instant_cast_inferred",
        "request_timestamp": 15.0, "actual_cast_seconds": 0.0}]
    assert extract_gcd_cast_windows(events, actions, source_id=7, skill_book=skills) == [
        (5.0, 8.0), (10.0, 11.0), (11.0, 13.0)]


@pytest.mark.parametrize("fire,thunder,begincast,expected", [
    (2900, 3525, None, "prepull_estimated"),
    (2900, 5400, None, "instant_cast_inferred"),
    (4100, 4725, None, "instant_cast_inferred"),
    (2900, 3525, 1500, "begincast_duration"),
])
def test_late_opening_cast_requires_evidence_of_clipped_precast(cs_skill_book, fire, thunder, begincast, expected):
    events = [
        {"type": "cast", "sourceID": 10, "timestamp": fire, "abilityGameID": 152},
        {"type": "cast", "sourceID": 10, "timestamp": thunder, "abilityGameID": 36986},
    ]
    if begincast is not None:
        events.insert(0, {"type": "begincast", "sourceID": 10, "timestamp": begincast,
                          "abilityGameID": 152, "duration": 1900})
    actions, _ = extract_supported_actions(
        {"fights": [{"start_time": 1000}], "events": events}, 10, cs_skill_book,
        actual_base_gcd=2.5, skill_table_base_gcd=2.5, action_queue_window_seconds=0.6,
    )
    assert actions[0]["cast_timing_source"] == expected
    if expected == "prepull_estimated":
        assert actions[0]["request_timestamp"] == pytest.approx(-0.1)


@pytest.mark.parametrize("payload,expected", [
    pytest.param({"events": [
        {"type": "begincast", "sourceID": 10, "timestamp": 1000, "duration": 1926,
         "abilityGameID": 3577, "ability": {"name": "炽炎"}},
        {"type": "cast", "sourceID": 10, "timestamp": 2382,
         "abilityGameID": 3577, "ability": {"name": "炽炎"}},
        {"type": "cast", "sourceID": 10, "timestamp": 2500,
         "abilityGameID": 25796, "ability": {"name": "详述"}},
    ]}, [
        {"cast_timing_source": "begincast_duration", "actual_cast_seconds": pytest.approx(1.926),
         "request_timestamp": pytest.approx(1.0)},
        {"cast_timing_source": "instant_skill", "request_timestamp": pytest.approx(2.5)},
    ], id="paired_begincast"),
    pytest.param({"fights": [{"start_time": 1000}], "events": [
        {"type": "cast", "sourceID": 10, "timestamp": 1000,
         "abilityGameID": 152, "ability": {"name": "爆炎"}},
    ]}, [
        {"cast_timing_source": "prepull_estimated",
         "request_timestamp": pytest.approx(1.0 - 3.5 + SLIDECAST_WINDOW_SECONDS)},
    ], id="cropped_prepull"),
    pytest.param({"events": [
        {"type": "begincast", "sourceID": 10, "timestamp": 12980, "duration": 1660,
         "abilityGameID": 3577, "ability": {"name": "炽炎"}},
        {"type": "applybuff", "sourceID": 10, "timestamp": 12983,
         "abilityGameID": 1000049, "ability": {"name": "强化药"}},
        {"type": "cast", "sourceID": 10, "timestamp": 14140,
         "abilityGameID": 3577, "ability": {"name": "炽炎"}},
    ]}, [
        {"action_key": "potion", "request_timestamp": pytest.approx(12.983)},
        {"action_key": "fire_iv", "request_timestamp": pytest.approx(12.983),
         "request_order_adjustment_seconds": pytest.approx(0.003)},
    ], id="queue_window_jitter"),
    pytest.param({"events": [
        {"type": "begincast", "sourceID": 10, "timestamp": 1000, "duration": 2000, "abilityGameID": 3577},
        {"type": "cast", "sourceID": 10, "timestamp": 1000.0005, "abilityGameID": 25796},
        {"type": "cast", "sourceID": 10, "timestamp": 2500, "abilityGameID": 3577},
    ]}, [
        {"request_timestamp": 1.0000005},
        {"request_timestamp": 1.0000005},
    ], id="sub_epsilon_jitter"),
    pytest.param({"events": [
        {"type": "begincast", "sourceID": 10, "timestamp": 258035, "duration": 3377, "abilityGameID": 154},
        {"type": "begincast", "sourceID": 10, "timestamp": 258833, "duration": 1930, "abilityGameID": 3576},
        {"type": "cast", "sourceID": 10, "timestamp": 260172, "abilityGameID": 7561},
        {"type": "cast", "sourceID": 10, "timestamp": 260797, "abilityGameID": 154},
    ]}, [
        {},
        {"cast_timing_source": "instant_cast_inferred", "actual_cast_seconds": 0.0, "request_timestamp": 260.797},
    ], id="interrupted_by_another_spell"),
    pytest.param({"events": [
        {"type": "begincast", "sourceID": 10, "timestamp": 1000, "duration": 1709,
         "abilityGameID": 154, "ability": {"name": "冰封"}},
        {"type": "cast", "sourceID": 10, "timestamp": 29000,
         "abilityGameID": 7561, "ability": {"name": "即刻咏唱"}},
        {"type": "cast", "sourceID": 10, "timestamp": 29713,
         "abilityGameID": 154, "ability": {"name": "冰封"}},
    ]}, [
        {},
        {"cast_timing_source": "instant_cast_inferred", "actual_cast_seconds": 0.0,
         "request_timestamp": pytest.approx(29.713)},
    ], id="cancelled_begincast"),
])
def test_request_timing_reconstruction(cs_skill_book, payload, expected):
    actions, ignored = extract_supported_actions(
        payload,
        10,
        cs_skill_book,
        actual_base_gcd=DEFAULT_BASE_GCD,
        skill_table_base_gcd=DEFAULT_BASE_GCD,
        action_queue_window_seconds=0.5,
    )

    assert ignored == {}
    for action, fields in zip(actions, expected, strict=True):
        assert {key: action[key] for key in fields} == fields
