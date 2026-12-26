"""训练样本构建的绝对时间回放、动作标签和泄漏检查。"""

from __future__ import annotations

import pytest
from ccg_config.versions import TRAINING_SAMPLE_SCHEMA_VERSION
from ccg_fflogs_convert.training.replay_samples import build_training_samples
from ccg_fixtures.scene import (
    build_test_scene_context,
    forced_movement_window_token,
    history_vector_value,
    raid_buff_window_token,
    targetable_window_token,
)


def _payload(actions: list[dict[str, object]], *, duration: float = 12.0) -> dict[str, object]:
    return {
        "fight_id": "absolute_timeline_demo",
        "job_tag": "black_mage",
        "player": "Tester",
        "encounter": "Demo",
        "duration": duration,
        "gcd_time": 2.46,
        "scene_context": build_test_scene_context(
            targetable_tokens=[
                targetable_window_token(0.0, duration, targetable=True, segment_kind="combat"),
            ],
        ),
        "actions": actions,
    }


def test_build_training_samples_uses_queue_for_sub_window_network_residual(
    cs_backend,
):
    """请求落在前一硬读条结束前 0.5 秒内时，由状态机容量一队列接住。"""
    cs_backend.init(actual_base_gcd=2.46, fight_remaining=12.0)
    fight_payload = _payload(
        [
            {
                "time_offset": 3.0,
                "request_time_offset": 0.0,
                "time_gap": 3.0,
                "action_key": "fire_iii",
                "fight_remaining": 9.0,
                "anchor": "combat",
                "cast_timing_source": "prepull_estimated",
            },
            {
                "time_offset": 5.96,
                "request_time_offset": 2.96,
                "time_gap": 2.96,
                "action_key": "blizzard_iii",
                "fight_remaining": 6.04,
                "anchor": "combat",
                "cast_timing_source": "begincast_duration",
            },
        ]
    )

    payload = build_training_samples(cs_backend, fight_payload)

    assert payload["sample_schema_version"] == TRAINING_SAMPLE_SCHEMA_VERSION
    assert payload["resolved_sequence"] == ["fire_iii", "blizzard_iii"]
    assert payload["samples"][0]["time_offset"] == 0.0
    assert payload["samples"][1]["time_offset"] == pytest.approx(2.96)
    assert payload["samples"][1]["label"]["queued"] is True
    assert payload["samples"][1]["request_time_offset"] == pytest.approx(2.96)
    assert payload["samples"][1]["label"]["accepted_offset"] > 0


def test_build_training_samples_records_ogcd_wait_as_policy_action(
    cs_backend,
):
    cs_backend.init(actual_base_gcd=2.46, fight_remaining=12.0)
    fight_payload = _payload(
        [
            {
                "time_offset": 3.444,
                "request_time_offset": 0.0,
                "time_gap": 3.444,
                "action_key": "fire_iii",
                "fight_remaining": 8.556,
                "anchor": "combat",
            },
            {
                "time_offset": 3.444,
                "request_time_offset": 3.444,
                "time_gap": 0.0,
                "action_key": "high_thunder",
                "fight_remaining": 8.556,
                "anchor": "combat",
            },
            {
                "time_offset": 6.0,
                "request_time_offset": 6.0,
                "time_gap": 2.556,
                "action_key": "blizzard_iii",
                "fight_remaining": 6.0,
                "anchor": "combat",
            },
            {
                "time_offset": 9.5,
                "request_time_offset": 9.5,
                "time_gap": 3.5,
                "action_key": "fire_iii",
                "fight_remaining": 2.5,
                "anchor": "combat",
            },
        ]
    )

    payload = build_training_samples(cs_backend, fight_payload)

    assert payload["resolved_sequence"][:4] == [
        "fire_iii",
        "high_thunder",
        "ogcd_wait",
        "blizzard_iii",
    ]
    wait_samples = [
        sample for sample in payload["samples"]
        if sample["label"]["action_key"] == "ogcd_wait"
    ]
    assert wait_samples
    for sample in wait_samples:
        assert sample["context"]["action_keys"][sample["label"]["action_index"]] == "ogcd_wait"
        assert sample["request_time_offset"] == sample["time_offset"]
    wait_token = payload["samples"][3]["context"]["skill_history_context"][-1]
    assert (wait_token["skill_key"], wait_token["skill_id"]) == ("ogcd_wait", 0)
    assert [sample["step"] for sample in payload["samples"]] == list(
        range(1, len(payload["samples"]) + 1)
    )
    source_step = 0
    for sample in payload["samples"]:
        if sample["label"]["action_key"] != "ogcd_wait":
            source_step += 1
        assert sample["source_step"] == source_step + (
            sample["label"]["action_key"] == "ogcd_wait"
        )


def test_build_training_samples_rejects_non_normalized_request_origin(
    cs_backend,
):
    fight_payload = _payload(
        [
            {
                "time_offset": 1.0,
                "request_time_offset": 1.0,
                "action_key": "lucid_dreaming",
            }
        ]
    )

    with pytest.raises(ValueError, match="must start at 0"):
        build_training_samples(cs_backend, fight_payload)


@pytest.mark.parametrize(
    "death_time", [0.0, 5.0, 5.123456789, 6.0],
    ids=["initial", "cancel_pending_effect", "fractional_timestamp", "keep_completed_history"],
)
@pytest.mark.parametrize("revival_kind", ["player_revived", "player_revived_lb3"])
def test_death_markers_retain_timestamp_and_settled_history(
    cs_backend, death_time, revival_kind,
):
    """死亡边界保留原始时间，只记录死亡前已结算的历史。"""
    actions = []
    if death_time:
        actions.append({
            "request_time_offset": 0.0, "action_key": "fire_iii",
            "actual_cast_seconds": 0.0 if death_time == 6.0 else 10.0,
        })
    actions.extend([
        {"request_time_offset": 6.0 if death_time else 0.0, "action_key": "lucid_dreaming"},
        {"request_time_offset": 12.0, "action_key": "blizzard_iii", "actual_cast_seconds": 0.0},
    ])
    fight = _payload(actions, duration=20.0)
    fight["external_events"] = [
        {"timestamp": death_time, "event_kind": "player_death"},
        {"timestamp": 6.0 if death_time else 0.0, "event_kind": revival_kind},
    ]
    fight["scene_context"] = build_test_scene_context(targetable_tokens=[
        targetable_window_token(0.0, 5.0, targetable=True, segment_kind="combat"),
        targetable_window_token(5.0, 6.0, targetable=False, segment_kind="downtime"),
        targetable_window_token(6.0, 20.0, targetable=True, segment_kind="combat"),
    ])
    cs_backend.init(actual_base_gcd=2.46, fight_remaining=20.0)
    payload = build_training_samples(cs_backend, fight)
    assert payload["history_markers"] == [{
        "token": "<dead/>", "timestamp": death_time, "after_history_length": 2 if death_time == 6.0 else 0,
        "step": 3 if death_time == 6.0 else 2 if death_time else 1,
    }]
    assert "<dead/>" not in payload["resolved_sequence"]
    final_context = payload["samples"][-1]["context"]
    expected_history = ["fire_iii", "ogcd_wait", "lucid_dreaming"] if death_time == 6.0 else ["lucid_dreaming"]
    assert [row["skill_key"] for row in final_context["skill_history_context"]] == expected_history
    for sample in payload["samples"]:
        assert "history_markers" not in sample["context"]
        assert "<dead/>" not in sample["context"]["action_keys"]


@pytest.mark.parametrize("death_time", [0.0, 5.0])
@pytest.mark.parametrize("same_time_actions, settled_actions", [
    (["potion"], ["potion"]),
    (["swiftcast", "potion"], ["swiftcast", "potion"]),
    (["fire_iii"], []),
])
@pytest.mark.parametrize("revive", [False, True])
def test_same_timestamp_logged_actions_precede_death(
    cs_backend, death_time, same_time_actions, settled_actions, revive,
):
    """同刻旧动作全部提交后才死亡；末条死亡执行重置但不引用不存在的后继样本。"""
    actions = [{"request_time_offset": 0.0, "action_key": "lucid_dreaming"}] if death_time else []
    actions.extend({"request_time_offset": death_time, "action_key": key} for key in same_time_actions)
    fight = _payload(actions, duration=20.0)
    fight["scene_context"]["raid_buff_window_context"]["tokens"] = [raid_buff_window_token(death_time, 10.0)]
    fight["external_events"] = [{"timestamp": death_time, "event_kind": "player_death"}]
    if revive:
        actions.append({"request_time_offset": 12.0, "action_key": "blizzard_iii"})
        fight["external_events"].append({"timestamp": 10.0, "event_kind": "player_revived"})
    cs_backend.init(actual_base_gcd=2.46, fight_remaining=20.0)
    payload = build_training_samples(cs_backend, fight)
    end = 12.0 if revive else death_time
    assert cs_backend.validate_at(end, "blizzard_iii").reason == ("cast_locked" if revive else "player_dead")
    expected = [a["action_key"] for a in actions]
    assert payload["resolved_sequence"] == expected
    assert all(sample["label"]["is_legal"] for sample in payload["samples"])
    for sample in payload["samples"]:
        if sample["time_offset"] == death_time:
            assert history_vector_value(
                sample["context"]["current_state_context"], "buff_state",
                "request_state.system.raid_buff_window.active",
            ) == 1.0
    if revive:
        expected_history = (["lucid_dreaming"] if death_time else []) + settled_actions
        assert payload["history_markers"] == [{
            "token": "<dead/>", "timestamp": death_time,
            "after_history_length": len(expected_history), "step": len(actions),
        }]
        history = payload["samples"][-1]["context"]["skill_history_context"]
        assert [row["skill_key"] for row in history] == expected_history
    else:
        assert payload["history_markers"] == []
        assert cs_backend.observe_at(end, format="seconds").context["mp"] == 0


@pytest.mark.parametrize("death_time", [0.0, 0.2])
def test_death_cancels_wait_and_marks_next_action(cs_backend, death_time):
    """同戳及两次请求间的死亡都关闭插入，复活后才有下一帧。"""
    fight = _payload([
        {"request_time_offset": 0.0, "action_key": "fire_iii", "actual_cast_seconds": 0.0},
        {"request_time_offset": 12.0, "action_key": "ley_lines"},
        {"request_time_offset": 13.0, "action_key": "blizzard_iii"},
    ], duration=20.0)
    fight["external_events"] = [
        {"timestamp": death_time, "event_kind": "player_death"},
        {"timestamp": 10.0, "event_kind": "player_revived"},
    ]
    cs_backend.init(actual_base_gcd=2.46, fight_remaining=20.0)
    payload = build_training_samples(cs_backend, fight)
    assert payload["resolved_sequence"] == ["fire_iii", "ley_lines", "blizzard_iii"]
    assert payload["history_markers"] == [{
        "token": "<dead/>", "timestamp": death_time, "after_history_length": 1, "step": 2,
    }]
    assert payload["samples"][1]["source_step"] == 2
    from ccg_fflogs_convert.source.reader import TrainingSourceReader
    reader = TrainingSourceReader(payload)
    assert reader.history_markers(0) == ()
    assert reader.history_markers(1) == tuple(payload["history_markers"])
    context = payload["samples"][2]["context"]
    assert context["skill_history_context"][-1]["skill_key"] == "ley_lines"
    revived_state = context["state_history_context"]
    assert history_vector_value(revived_state, "player_state", "request_state.mp", token_index=-1) == 2200.0
    assert history_vector_value(revived_state, "player_state", "previous_action_after.mp", token_index=-1) == 8000.0


def test_logged_action_strictly_after_death_still_requires_revival(cs_backend):
    """同刻顺序修复不能放过死亡之后尚未复活的真实请求。"""
    fight = _payload([
        {"request_time_offset": 0.0, "action_key": "lucid_dreaming"},
        {"request_time_offset": 5.0, "action_key": "potion"},
    ])
    fight["external_events"] = [{"timestamp": 4.9999, "event_kind": "player_death"}]
    cs_backend.init(actual_base_gcd=2.46, fight_remaining=12.0)
    with pytest.raises(ValueError, match="reason=player_dead"):
        build_training_samples(cs_backend, fight)


@pytest.mark.parametrize("event", [
    {"timestamp": 0.0, "event_kind": "player_death", "mp": 2000},
    {"timestamp": 0.0, "event_kind": "player_revived", "mp": -1},
    {"timestamp": 0.0, "event_kind": "player_revived", "mp": True},
    {"timestamp": 0.0, "event_kind": "player_revived", "mp": 2.5},
    {"timestamp": float("nan"), "event_kind": "player_revived"},
    {"timestamp": 0.0, "event_kind": "player_revived_lb3", "mp": 0},
    {"timestamp": 0.0, "event_kind": "player_revived_lb3", "mp": 2000},
])
def test_player_lifecycle_facts_reject_invalid_payload(cs_backend, event):
    fight = _payload([{"request_time_offset": 0.0, "action_key": "lucid_dreaming"}])
    fight["external_events"] = [event]
    cs_backend.init(actual_base_gcd=2.46, fight_remaining=12.0)
    with pytest.raises(ValueError, match="external scene event|invalid type|Out of range float"):
        build_training_samples(cs_backend, fight)


def test_live_and_bc_death_boundary_after_queued_cast(cs_backend):
    from ccg_runtime.engine.scheduler import DecisionScheduler

    actions = [
        {"request_time_offset": 0.0, "action_key": "fire_iii", "actual_cast_seconds": 0.0},
        {"request_time_offset": 2.0, "action_key": "blizzard_iii"},
        {"request_time_offset": 5.0, "action_key": "fire_iii"},
    ]
    events = [{"timestamp": 2.2, "event_kind": "player_death"},
              {"timestamp": 4.0, "event_kind": "player_revived_lb3"}]
    fight = _payload(actions)
    fight["external_events"] = events
    cs_backend.init(actual_base_gcd=2.46, fight_remaining=12.0)
    payload = build_training_samples(cs_backend, fight)
    assert payload["resolved_sequence"] == ["fire_iii", "ogcd_wait", "blizzard_iii", "fire_iii"]
    assert payload["samples"][2]["source_step"] == 2
    assert payload["samples"][2]["label"]["queued"]
    assert payload["history_markers"] == [
        {"token": "<dead/>", "timestamp": 2.2, "after_history_length": 2, "step": 4}
    ]

    cs_backend.init(actual_base_gcd=2.46, fight_remaining=12.0)
    scheduler = DecisionScheduler(cs_backend)
    state = scheduler.step(scheduler.observe_at(0.0), "fire_iii", actual_cast_seconds=0.0)
    cs_backend.record_policy_action(state.timestamp, "ogcd_wait")
    assert cs_backend.submit_action(2.0, "blizzard_iii").queued
    cs_backend.apply_external_events(events[:1])
    assert not any(cs_backend.observe_at(2.2, format="vector").context["action_legal_mask"])
    cs_backend.apply_external_events(events[1:])
    live = cs_backend.observe_at(5.0, format="vector").context
    assert live["history_markers"] == [{"token": "<dead/>", "timestamp": 2.2, "after_history_length": 2}]
    for key in ("skill_history_context", "action_legal_mask", "current_state_context"):
        assert live[key] == payload["samples"][-1]["context"][key]


def _label_payload(actions: list[dict[str, object]], *, duration: float = 10.0) -> dict[str, object]:
    return {
        "fight_id": "label_demo",
        "job_tag": "black_mage",
        "player": "Tester",
        "encounter": "Demo",
        "duration": duration,
        "scene_context": build_test_scene_context(
            targetable_tokens=[
                targetable_window_token(0.0, duration, targetable=True, segment_kind="combat"),
            ],
        ),
        "actions": actions,
    }


def test_build_training_samples_uses_pre_action_context_as_label_input(
    cs_backend,
):
    fight_payload = _label_payload([
        {"request_time_offset": 0.0, "action_key": "fire_iii", "actual_cast_seconds": 0.0},
        {"request_time_offset": 0.9, "action_key": "amplifier"},
    ])

    payload = build_training_samples(cs_backend, fight_payload)
    first_sample = payload["samples"][0]
    second_sample = payload["samples"][1]

    assert first_sample["context"]["skill_history_context"] == []
    assert first_sample["context"]["state_history_context"]["tokens"] == []
    assert second_sample["context"]["skill_history_context"][-1]["skill_key"] == "fire_iii"
    assert second_sample["context"]["state_history_context"]["tokens"]


def test_queued_label_matches_a_legal_output_action(cs_backend):
    cs_backend.init(actual_base_gcd=2.46, fight_remaining=10.0)
    fight_payload = _label_payload(
        [
            {
                "time_offset": 3.444,
                "request_time_offset": 0.0,
                "action_key": "fire_iii",
            },
            {
                "time_offset": 6.404,
                "request_time_offset": 2.96,
                "action_key": "blizzard_iii",
            },
        ]
    )

    payload = build_training_samples(cs_backend, fight_payload)
    sample = payload["samples"][1]
    index = sample["context"]["action_keys"].index("blizzard_iii")

    assert sample["label"]["queued"] is True
    assert sample["label"]["is_legal"] is True
    assert sample["context"]["action_legal_mask"][index] is True
    assert sample["label"]["action_index"] == index


def test_build_training_samples_raises_on_explicit_label_leak(cs_backend):
    seeded = cs_backend.submit_action(0.0, "lucid_dreaming")
    assert seeded.accepted
    fight_payload = _label_payload(
        [
            {
                "time_offset": 3.5,
                "request_time_offset": 0.0,
                "action_key": "fire_iii",
            }
        ]
    )

    with pytest.raises(AssertionError, match="label leak"):
        build_training_samples(cs_backend, fight_payload)


def test_find_action_index_raises_when_action_missing():
    """输出动作缺失时必须抛错，禁止静默返回 0 错标训练标签。"""
    from ccg_fflogs_convert.training.replay_samples import _find_action_index

    with pytest.raises(ValueError, match="not present in action_keys"):
        _find_action_index(["fire_iii"], "ogcd_wait")


def test_build_training_samples_keeps_absolute_scene_context_and_syncs_runtime_flags(cs_backend):
    fight_payload = {
        "fight_id": "scene_demo",
        "job_tag": "black_mage",
        "player": "Tester",
        "encounter": "Demo",
        "duration": 11.0,
        "scene_context": build_test_scene_context(
            targetable_tokens=[
                targetable_window_token(0.0, 2.0, targetable=True, segment_kind="combat"),
                targetable_window_token(2.0, 5.0, targetable=False, segment_kind="downtime"),
                targetable_window_token(5.0, 11.0, targetable=True, segment_kind="combat_final"),
            ],
            forced_movement_tokens=[
                forced_movement_window_token(0.0, 1.5),
            ],
            raid_buff_tokens=[
                raid_buff_window_token(0.0, 4.0),
            ],
        ),
        "actions": [
            {
                "time_offset": 0.0,
                "request_time_offset": 0.0,
                "time_gap": 0.0,
                "action_key": "lucid_dreaming",
                "fight_remaining": 11.0,
                "anchor": "combat",
            },
            {
                "time_offset": 3.0,
                "request_time_offset": 3.0,
                "time_gap": 3.0,
                "action_key": "potion",
                "fight_remaining": 8.0,
                "anchor": "downtime_1",
            },
            {"request_time_offset": 6.0, "action_key": "fire_iii"},
        ],
    }

    payload = build_training_samples(cs_backend, fight_payload)

    assert payload["resolved_sequence"] == ["lucid_dreaming", "potion", "fire_iii"]
    context = payload["samples"][-1]["context"]
    assert [row["skill_key"] for row in context["skill_history_context"]] == ["lucid_dreaming", "potion"]
    states = context["state_history_context"]
    assert history_vector_value(states, "player_state", "request_state.is_moving") == 1.0
    assert history_vector_value(
        states, "buff_state", "previous_action_after.system.raid_buff_window.remaining_seconds", token_index=1,
    ) == 4.0
    for index, remaining in enumerate((4.0, 1.0)):
        assert history_vector_value(
            states, "buff_state", "request_state.system.raid_buff_window.active", token_index=index,
        ) == 1.0
        assert history_vector_value(
            states, "buff_state", "request_state.system.raid_buff_window.remaining_seconds", token_index=index,
        ) == remaining
    assert context["scene_context"] == fight_payload["scene_context"]


def test_build_training_samples_keeps_boundary_action_before_inset_downtime(cs_backend):
    fight_payload = {
        "fight_id": "downtime_boundary_demo",
        "job_tag": "black_mage",
        "player": "Tester",
        "encounter": "Demo",
        "duration": 10.0,
        "scene_context": build_test_scene_context(
            targetable_tokens=[
                targetable_window_token(0.0, 3.0001, targetable=True, segment_kind="combat"),
                targetable_window_token(3.0001, 5.0, targetable=False, segment_kind="downtime"),
                targetable_window_token(5.0, 10.0, targetable=True, segment_kind="combat_final"),
            ],
        ),
        "actions": [
            {
                "time_offset": 0.0,
                "request_time_offset": 0.0,
                "time_gap": 0.0,
                "action_key": "lucid_dreaming",
                "fight_remaining": 10.0,
                "anchor": "combat",
            },
            {
                "time_offset": 3.0,
                "request_time_offset": 3.0,
                "time_gap": 3.0,
                "action_key": "fire_iii",
                "fight_remaining": 7.0,
                "anchor": "downtime_1",
                "boss_untargetable": True,
                "next_downtime_eta": 0.0,
            }
        ],
    }

    payload = build_training_samples(cs_backend, fight_payload)

    assert payload["samples"][-1]["label"]["action_key"] == "fire_iii"
    assert payload["samples"][-1]["label"]["is_legal"] is True


def test_only_synthetic_wait_uses_the_decision_delay(cs_backend):
    from ccg_fflogs_convert.source.reader import TrainingSourceReader
    from ccg_runtime.engine.scheduler import DecisionScheduler

    cs_backend.init(actual_base_gcd=2.46, fight_remaining=12.0)
    scheduler = DecisionScheduler(cs_backend)
    initial = scheduler.observe_at(0.0)
    live = scheduler.step(initial, "fire_iii", actual_cast_seconds=0.0)
    assert live.timestamp == 0.60
    live_gcd = scheduler.step(live, "ogcd_wait")

    def convert(at):
        cs_backend.init(actual_base_gcd=2.46, fight_remaining=12.0)
        actions = [{"request_time_offset": 0.0, "action_key": "fire_iii", "actual_cast_seconds": 0.0}]
        if at is not None:
            actions.append({"request_time_offset": at, "action_key": "amplifier"})
        actions.append({"request_time_offset": 2.5, "action_key": "blizzard_iii"})
        return build_training_samples(cs_backend, _payload(actions))

    wait, gcd = convert(None)["samples"][1:]
    assert gcd["time_offset"] == pytest.approx(live_gcd.timestamp, abs=1e-12)
    assert gcd["request_time_offset"] == 2.5
    real, following = convert(0.8754321)["samples"][1:3]
    assert wait["label"]["action_key"] == "ogcd_wait"
    assert real["label"]["action_key"] == "amplifier"
    assert real["request_time_offset"] == 0.8754321
    assert real["time_offset"] == 0.8754321
    assert wait["time_offset"] == live.timestamp
    assert following["label"]["action_key"] == "ogcd_wait"
    assert following["time_offset"] == pytest.approx(0.8754321 + 0.5)
    token = real["context"]["current_state_context"]
    assert history_vector_value(token, "player_state", "request_state.time_seconds") == real["time_offset"]
    assert following["context"]["state_history_context"]["tokens"][-1] == token["tokens"][0]

    early = convert(0.25)
    assert early["samples"][1]["label"]["action_key"] == "amplifier"
    assert early["samples"][1]["time_offset"] == 0.25
    assert early["samples"][2]["context"]["skill_history_context"][-1]["skill_key"] == "amplifier"
    reader = TrainingSourceReader(early)
    assert reader.num_samples == len(early["samples"])
    assert reader.history_length(1) == 1
    assert reader.history_length(2) == 2


@pytest.mark.parametrize("cast", [0.0, 0.4, 0.6, 0.9, 1.0])
def test_logged_gcd_preserves_queued_ogcd_effect_order(cs_backend, cast):
    sequence = [
        ("blizzard_iii", 0.0, 0.0),
        ("swiftcast", 0.25, 0.0),
        ("swiftcast", 39.75, 0.0),
        ("fire_iii", 39.85, cast),
    ]
    if cast == 0.0:
        sequence.append(("manafont", 40.0, 0.0))
    sequence.append(("blizzard_iii", 42.1, 0.0))
    actions = [
        {"action_key": key, "request_time_offset": start, "time_offset": start + max(0.0, seconds - 0.5),
         "actual_cast_seconds": seconds, "raw_event_index": index}
        for index, (key, start, seconds) in enumerate(sequence)
    ]
    cs_backend.init(actual_base_gcd=2.5, fight_remaining=50.0)
    samples = build_training_samples(cs_backend, _payload(actions, duration=50.0))["samples"]
    real = [s for s in samples if s["label"]["action_key"] != "ogcd_wait"]
    assert [s["label"]["raw_event_index"] for s in real] == list(range(len(actions)))
    assert real[2]["label"]["queued"]
    assert [s["request_time_offset"] for s in real] == [a["request_time_offset"] for a in actions]
    assert all(s["label"]["request_order_adjustment_seconds"] == 0.0 for s in real)
    assert real[2]["label"]["effect_offset"] == pytest.approx(0.1 if cast <= 0.9 else 0.5)
    assert real[3]["label"]["accepted_offset"] == 0.0
    assert real[3]["label"]["effect_offset"] == pytest.approx(max(0.0, cast - 0.5))
    assert real[-1]["label"]["accepted_offset"] == pytest.approx(0.25)
    for field in ("time_offset", "request_time_offset"):
        times = [sample[field] for sample in samples]
        assert times == sorted(times)
    history = real[-1]["context"]["skill_history_context"]
    assert [s["skill_key"] for s in history if s["skill_key"] != "ogcd_wait"] == [
        action["action_key"] for action in actions[:-1]
    ]


def test_logged_short_cast_settles_before_both_ogcds(cs_backend):
    sequence = [
        ("fire_iii", 0.0, 0.0),
        ("blizzard_iii", 2.0, 0.4),
        ("lucid_dreaming", 2.1, 0.0),
        ("swiftcast", 2.2, 0.0),
        ("fire_iii", 4.4, 0.0),
    ]
    actions = [
        {"action_key": key, "request_time_offset": at, "time_offset": at, "actual_cast_seconds": cast}
        for key, at, cast in sequence
    ]
    cs_backend.init(actual_base_gcd=2.5, fight_remaining=12.0)
    samples = build_training_samples(cs_backend, _payload(actions))["samples"]
    real = [sample for sample in samples if sample["label"]["action_key"] != "ogcd_wait"]
    assert [sample["request_time_offset"] for sample in real] == [at for _, at, _ in sequence]
    assert [sample["label"]["cast_time_seconds"] for sample in real] == [cast for _, _, cast in sequence]
    assert [sample["label"]["accepted_offset"] for sample in real] == pytest.approx([0, 0.1, 0, 0, 0.1])
    assert [sample["label"]["effect_offset"] for sample in real] == pytest.approx([0, 0.1, 0, 0, 0.1])
    assert [
        row["skill_key"] for row in real[-1]["context"]["skill_history_context"]
        if row["skill_key"] != "ogcd_wait"
    ] == [key for key, _, _ in sequence[:-1]]


def test_logged_effect_correction_does_not_reject_a_previously_accepted_action(cs_backend):
    # 提前结算冰3会使随后依赖星极火的魔泉被拒绝，保留原本能通过的请求。
    actions = [
        {"action_key": key, "request_time_offset": at, "time_offset": at, "actual_cast_seconds": cast}
        for key, at, cast in (
            ("fire_iii", 0.0, 0.0),
            ("blizzard_iii", 2.0, 0.4),
            ("manafont", 2.1, 0.0),
            ("fire_iii", 5.0, 0.0),
        )
    ]
    cs_backend.init(actual_base_gcd=2.5, fight_remaining=12.0)
    samples = build_training_samples(cs_backend, _payload(actions))["samples"]
    real = [sample for sample in samples if sample["label"]["action_key"] != "ogcd_wait"]
    assert [sample["label"]["action_key"] for sample in real] == [action["action_key"] for action in actions]
    assert [sample["request_time_offset"] for sample in real] == [action["request_time_offset"] for action in actions]
    assert real[1]["label"]["effect_offset"] == 0.5
    assert real[2]["label"]["effect_offset"] == 0.0


def test_queued_gcd_does_not_end_the_players_weave(cs_backend):
    actions = [
        {"request_time_offset": 0.0, "action_key": "fire_iii", "actual_cast_seconds": 0.0},
        {"request_time_offset": 2.0, "action_key": "blizzard_iii", "actual_cast_seconds": 0.0},
        {"request_time_offset": 2.1, "action_key": "lucid_dreaming"},
        {"request_time_offset": 4.5, "action_key": "fire_iii", "actual_cast_seconds": 0.0},
    ]
    cs_backend.init(actual_base_gcd=2.5, fight_remaining=12.0)
    converted = build_training_samples(cs_backend, _payload(actions))
    assert converted["resolved_sequence"][:3] == ["fire_iii", "blizzard_iii", "lucid_dreaming"]
    samples = converted["samples"]
    real = [s for s in samples if s["label"]["action_key"] != "ogcd_wait"]
    assert [s["source_step"] for s in real] == [1, 2, 3, 4]
    assert real[1]["label"]["accepted_offset"] == 0.5
    assert real[2]["time_offset"] == 2.1
    assert real[2]["context"]["action_legal_mask"][real[2]["label"]["action_index"]]
    assert [s["skill_key"] for s in real[-1]["context"]["skill_history_context"]][:3] == [
        "fire_iii", "lucid_dreaming", "blizzard_iii",
    ]


def test_wait_uses_the_whole_fight_and_actual_window_opening(cs_backend):
    from random import Random

    # 先有空窗口，之后两个瞬发窗口首插延迟分别为 0.5 和 0.75 秒。
    actions = [
        {"request_time_offset": 0.0, "action_key": "fire_iii", "actual_cast_seconds": 0.0},
        {"request_time_offset": 2.0, "action_key": "blizzard_iii", "actual_cast_seconds": 0.0},
        {"request_time_offset": 3.0, "action_key": "lucid_dreaming"},
        {"request_time_offset": 3.6, "action_key": "swiftcast"},
        {"request_time_offset": 5.0, "action_key": "fire_iii", "actual_cast_seconds": 0.0},
        {"request_time_offset": 5.75, "action_key": "amplifier"},
        {"request_time_offset": 7.5, "action_key": "blizzard_iii", "actual_cast_seconds": 1.0},
        {"request_time_offset": 8.6, "action_key": "potion"},
    ]
    fight = _payload(actions)
    for _ in range(2):
        cs_backend.init(actual_base_gcd=2.5, fight_remaining=12.0)
        converted = build_training_samples(cs_backend, fight)
        samples = converted["samples"]
        assert samples[1]["label"]["action_key"] == "ogcd_wait"
        assert samples[1]["time_offset"] == pytest.approx(Random(fight["fight_id"]).gauss(0.625, 0.125))
        assert [s["time_offset"] for s in samples if s["label"]["action_key"] in {
            "lucid_dreaming", "swiftcast", "amplifier", "potion",
        }] == [3.0, 3.6, 5.75, 8.6]
        assert "window" not in samples[1]["context"]
