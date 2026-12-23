"""团辅与目标数量场景窗口构造测试。"""

from __future__ import annotations

from ccg_fflogs_convert.scene.scene_builders import (
    build_raid_buff_window_context,
    build_target_count_window_context,
    build_target_count_window_token,
)


def test_raid_buff_markers_average_same_window():
    context = build_raid_buff_window_context(
        [
            {"timestamp": 100.0, "action_key": "amplifier"},
            {"timestamp": 102.0, "action_key": "raid_buff_b"},
            {"timestamp": 220.0, "action_key": "amplifier"},
        ],
        fight_start=100.0,
        window_duration=20.0,
        marker_keys=("amplifier", "raid_buff_b"),
    )

    assert context["feature_keys"] == [
        "start_offset_seconds",
        "end_offset_seconds",
        "duration_seconds",
        "source.amplifier",
        "source.raid_buff_b",
    ]
    assert context["tokens"] == [
        [1.0, 21.0, 20.0, 1.0, 1.0],
        [120.0, 140.0, 20.0, 1.0, 0.0],
    ]


def test_target_count_window_context_marks_only_replayed_multi_target_windows(cs_backend, cs_skill_book):
    context = build_target_count_window_context(
        [
            {"type": "damage", "sourceID": 10, "timestamp": 1000, "abilityGameID": 25794, "targetID": 201},
            {"type": "damage", "sourceID": 10, "timestamp": 5000, "abilityGameID": 25794, "targetID": 201},
            {"type": "damage", "sourceID": 10, "timestamp": 5000, "abilityGameID": 25794, "targetID": 202},
            {"type": "damage", "sourceID": 10, "timestamp": 9000, "abilityGameID": 25794, "targetID": 201},
            {"type": "damage", "sourceID": 10, "timestamp": 9000, "abilityGameID": 25794, "targetID": 202},
            {"type": "damage", "sourceID": 10, "timestamp": 19000, "abilityGameID": 25794, "targetID": 201},
        ],
        source_id=10,
        skill_book=cs_skill_book,
        fight_start=0.0,
        fight_end=20.0,
    )

    assert context["feature_keys"] == [
        "start_offset_seconds",
        "end_offset_seconds",
        "duration_seconds",
        "target_count",
    ]
    assert context["tokens"] == [
        build_target_count_window_token(5.0, 6.5, 2),
        build_target_count_window_token(9.0, 10.5, 2),
    ]
