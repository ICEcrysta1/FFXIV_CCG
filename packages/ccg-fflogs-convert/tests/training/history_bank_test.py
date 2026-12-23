"""完整与增量历史的连续性、冻结行复用及真实回放等价性。"""

from __future__ import annotations

from copy import deepcopy
from itertools import pairwise

import pytest
from ccg_fflogs_convert import build_training_samples
from ccg_fflogs_convert.training.history_bank import HistoryPrefixInterner

from tests.helpers import (
    build_test_history_context,
    build_test_scene_context,
    forced_movement_window_token,
    raid_buff_window_token,
    targetable_window_token,
)


def _history_lists(context):
    return (
        context["skill_history_context"],
        context["state_history_context"]["tokens"],
        context["state_history_context"]["execution_metrics"],
    )


def _intern(interner, context, index=0):
    interner.intern(context, sample_index=index, fight_id="history_regression")


def test_history_interner_preserves_content_and_lists_for_equal_and_growing_prefixes():
    """等长观测与一次新增多条均保留完整内容，只共享已冻结行。"""
    interner = HistoryPrefixInterner()
    previous = None
    for sample_index, length in enumerate((0, 2, 2, 5)):
        context = build_test_history_context(length)
        original = deepcopy(context)
        original_lists = _history_lists(context)
        original_rows = [list(rows) for rows in original_lists]
        _intern(interner, context, sample_index)

        assert context == original
        for field_index, rows in enumerate(_history_lists(context)):
            assert type(rows) is list
            assert rows is original_lists[field_index]
            previous_rows = _history_lists(previous)[field_index] if previous else []
            if previous is not None:
                assert rows is not previous_rows
            for row_index, row in enumerate(rows):
                expected = (previous_rows[row_index] if row_index < len(previous_rows)
                            else original_rows[field_index][row_index])
                assert row is expected
        previous = context


@pytest.mark.parametrize("field_index", [0, 1, 2])
@pytest.mark.parametrize("change", ["value", "reorder"])
def test_history_interner_rejects_changed_or_reordered_prefixes(field_index, change):
    """三个历史通道的旧行均不可被回填或重排，失败不应部分改写新观测。"""
    interner = HistoryPrefixInterner()
    _intern(interner, build_test_history_context(2))
    context = build_test_history_context(3)
    rows = _history_lists(context)[field_index]
    if change == "reorder":
        rows[0], rows[1] = rows[1], rows[0]
    elif field_index == 0:
        rows[0]["potency"] += 1.0
    elif field_index == 1:
        rows[0]["player_state"][0] += 1.0
    else:
        rows[0]["cumulative_dot_potency"] += 1.0
    original_row_ids = [[id(row) for row in field] for field in _history_lists(context)]

    with pytest.raises(ValueError, match="history prefix changed"):
        _intern(interner, context, 1)

    assert [[id(row) for row in field] for field in _history_lists(context)] == original_row_ids


def test_history_interner_rejects_backwards_length():
    interner = HistoryPrefixInterner()
    _intern(interner, build_test_history_context(2))
    with pytest.raises(ValueError, match="history length moved backwards"):
        _intern(interner, build_test_history_context(1), 1)


@pytest.mark.parametrize("field_index", [0, 1, 2])
def test_history_interner_requires_matching_history_lengths(field_index):
    context = build_test_history_context(2)
    _history_lists(context)[field_index].pop()
    with pytest.raises(ValueError, match="history length mismatch"):
        _intern(HistoryPrefixInterner(), context)


def test_history_interner_retains_one_large_state_vector_per_unique_history_row():
    """重复观测增加前缀引用，不能重复保留每行的大状态向量。"""
    interner = HistoryPrefixInterner()
    contexts = []
    lengths = [length for length in range(33) for _ in range(3)]
    for sample_index, length in enumerate(lengths):
        context = build_test_history_context(length)
        _intern(interner, context, sample_index)
        contexts.append(context)

    state_rows = [row for context in contexts for row in _history_lists(context)[1]]
    assert len(state_rows) == sum(lengths)
    assert len({id(row) for row in state_rows}) == max(lengths)
    vectors = [vector for row in state_rows for vector in row.values()]
    assert len({id(vector) for vector in vectors}) == max(lengths) * 4
    for field_index in range(3):
        assert len({id(_history_lists(context)[field_index]) for context in contexts}) == len(contexts)
        assert len({id(row) for context in contexts for row in _history_lists(context)[field_index]}) == max(lengths)


def _delta(start: int, end: int) -> dict[str, object]:
    return {
        "history_start": start,
        "history_cursor": end,
        "skill_history_context": [
            {"skill_key": f"skill_{index}", "kind": index % 2, "potency": float(index)}
            for index in range(start, end)
        ],
        "state_history_context": {
            "tokens": [{"player_state": [float(index), -0.0]} for index in range(start, end)],
            "execution_metrics": [
                {"cumulative_dot_potency": float(index * 60)} for index in range(start, end)
            ],
        },
        "current_state_context": {"tokens": [{"player_state": [float(end)]}]},
        "action_values": [1.0, 2.0],
    }


def _replace_channel(context, index, value):
    if index == 0:
        context["skill_history_context"] = value
    else:
        key = "tokens" if index == 1 else "execution_metrics"
        context["state_history_context"][key] = value


def _seeded_interner():
    interner = HistoryPrefixInterner()
    prefix = _delta(0, 2)
    interner.append_delta(prefix)
    return interner, prefix


def test_delta_append_supports_empty_equal_and_multiple_new_rows_without_mutating_old_lists():
    """新增数由游标决定；后续追加不能扩大之前样本的前缀列表。"""
    interner = HistoryPrefixInterner()
    observations = []
    snapshots = []
    unique_rows = [[], [], []]
    for start, end in ((0, 0), (0, 2), (2, 2), (2, 5), (5, 5)):
        context = _delta(start, end)
        delta_lists = _history_lists(context)
        new_rows = [list(rows) for rows in delta_lists]
        current = context["current_state_context"]
        action_values = context["action_values"]

        interner.append_delta(context)

        assert interner.cursor == end
        assert context["history_cursor"] == end
        assert "history_start" not in context
        assert context["current_state_context"] is current
        assert context["action_values"] is action_values
        for index, rows in enumerate(_history_lists(context)):
            unique_rows[index].extend(new_rows[index])
            assert rows is delta_lists[index]
            assert len(rows) == end
            assert all(row is expected for row, expected in zip(rows, unique_rows[index], strict=True))
            assert all(rows is not _history_lists(previous)[index] for previous in observations)
        assert observations == snapshots
        observations.append(context)
        snapshots.append(deepcopy(context))

    assert len({id(row) for context in observations for row in _history_lists(context)[1]}) == 5


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("history_start", -1),
        ("history_start", 0),
        ("history_start", 1),
        ("history_start", 3),
        ("history_start", True),
        ("history_start", False),
        ("history_start", 2.0),
        ("history_start", "2"),
        ("history_start", None),
        ("history_cursor", -1),
        ("history_cursor", 1),
        ("history_cursor", True),
        ("history_cursor", False),
        ("history_cursor", 3.0),
        ("history_cursor", "3"),
        ("history_cursor", None),
    ],
)
def test_delta_append_rejects_wrong_or_non_integer_cursors_without_changing_collected_prefix(field, value):
    interner, prefix = _seeded_interner()
    context = _delta(2, 3)
    context[field] = value
    unchanged = deepcopy(context)
    prefix_snapshot = deepcopy(prefix)

    with pytest.raises(ValueError, match="incremental history cursor"):
        interner.append_delta(context)

    assert context == unchanged
    assert prefix == prefix_snapshot
    assert interner.cursor == 2
    # 错误包不能消费游标，下一份连续包仍可追加。
    interner.append_delta(_delta(2, 3))
    assert interner.cursor == 3


@pytest.mark.parametrize("field", ["history_start", "history_cursor"])
def test_delta_append_requires_both_transport_cursors(field):
    context = _delta(0, 0)
    del context[field]
    with pytest.raises(ValueError, match="incremental history cursor"):
        HistoryPrefixInterner().append_delta(context)


@pytest.mark.parametrize("channel", [0, 1, 2])
@pytest.mark.parametrize("invalid", ["missing_row", "extra_row", "tuple", "null"])
def test_delta_append_requires_three_list_channels_matching_cursor_span(channel, invalid):
    interner, prefix = _seeded_interner()
    context = _delta(2, 3)
    rows = _history_lists(context)[channel]
    if invalid == "missing_row":
        rows.pop()
    elif invalid == "extra_row":
        rows.append(deepcopy(rows[0]))
    else:
        _replace_channel(context, channel, tuple(rows) if invalid == "tuple" else None)
    unchanged = deepcopy(context)
    old_rows = [list(rows) for rows in _history_lists(prefix)]

    with pytest.raises(ValueError, match="incremental .* history length mismatch"):
        interner.append_delta(context)

    assert context == unchanged
    assert interner.cursor == 2
    for old, current in zip(old_rows, _history_lists(prefix), strict=True):
        assert all(a is b for a, b in zip(old, current, strict=True))


def test_delta_append_rejects_claimed_future_cursor_without_corresponding_rows():
    interner, _prefix = _seeded_interner()
    context = _delta(2, 3)
    context["history_cursor"] = 20
    with pytest.raises(ValueError, match="incremental .* history length mismatch"):
        interner.append_delta(context)
    assert interner.cursor == 2


@pytest.mark.parametrize("channel", [0, 1, 2])
@pytest.mark.parametrize("row", [None, [], "invalid"])
def test_delta_append_rejects_non_mapping_new_rows_atomically(channel, row):
    interner, prefix = _seeded_interner()
    context = _delta(2, 3)
    _history_lists(context)[channel][0] = row
    unchanged = deepcopy(context)
    prefix_snapshot = deepcopy(prefix)

    with pytest.raises(ValueError, match="incremental history rows must contain mappings"):
        interner.append_delta(context)

    assert context == unchanged
    assert prefix == prefix_snapshot
    assert interner.cursor == 2


@pytest.mark.parametrize("state_context", [None, [], "invalid"])
def test_delta_append_requires_state_context_mapping(state_context):
    context = _delta(0, 0)
    context["state_history_context"] = state_context
    with pytest.raises(TypeError, match="state_history_context must be a mapping"):
        HistoryPrefixInterner().append_delta(context)


def test_delta_append_never_deep_compares_already_frozen_rows():
    """旧行可以拒绝任意相等比较，增量追加仍必须只借用其引用。"""
    class UncomparableFrozenRow(dict):
        def __eq__(self, _other):
            raise AssertionError("已经冻结的历史行不可再次做深比较")

        def __ne__(self, _other):
            raise AssertionError("已经冻结的历史行不可再次做深比较")

    interner = HistoryPrefixInterner()
    first = _delta(0, 2)
    for rows in _history_lists(first):
        rows[:] = [UncomparableFrozenRow(row) for row in rows]
    interner.append_delta(first)
    old_rows = [list(rows) for rows in _history_lists(first)]

    for start, end in ((2, 2), (2, 5), (5, 5)):
        context = _delta(start, end)
        interner.append_delta(context)
        assert interner.cursor == end
        for old, current in zip(old_rows, _history_lists(context), strict=True):
            assert all(current[index] is row for index, row in enumerate(old))
    assert all(len(rows) == 2 for rows in _history_lists(first))


def _fight_payload(with_boundaries: bool):
    duration = 12.0
    targetable = [targetable_window_token(0.0, duration, targetable=True, segment_kind="combat")]
    movement = []
    raid_buffs = []
    if with_boundaries:
        # 所有真实请求均在 Boss 可选中的窗口；6 秒处统一恢复场景事实。
        targetable = [
            targetable_window_token(0.0, 4.0, targetable=True, segment_kind="combat"),
            targetable_window_token(4.0, 6.0, targetable=False, segment_kind="downtime"),
            targetable_window_token(6.0, duration, targetable=True, segment_kind="combat_final"),
        ]
        movement = [forced_movement_window_token(4.0, 6.0)]
        raid_buffs = [raid_buff_window_token(0.0, 6.0)]
    return {
        "fight_id": f"incremental_history_{with_boundaries}",
        "job_tag": "black_mage",
        "duration": duration,
        "scene_context": build_test_scene_context(
            targetable_tokens=targetable,
            forced_movement_tokens=movement,
            raid_buff_tokens=raid_buffs,
        ),
        "actions": [
            {"time_offset": timestamp, "request_time_offset": timestamp, "action_key": action,
             "time_gap": gap, "fight_remaining": duration - timestamp, "anchor": "combat"}
            for timestamp, action, gap in (
                (0.0, "fire_iii", 3.444),
                (3.444, "high_thunder", 0.0),
                (6.0, "blizzard_iii", 2.556),
                (9.5, "fire_iii", 3.5),
            )
        ],
    }


@pytest.mark.parametrize("with_boundaries", [False, True], ids=["dot_wait", "dot_wait_scene_boundaries"])
def test_real_incremental_replay_matches_full_context_and_transfers_each_history_row_once(
    cs_backend, cs_skill_book, monkeypatch, with_boundaries,
):
    """真实回放逐值相同；传输量只随新增 bank 行数增长。"""
    fight = _fight_payload(with_boundaries)
    cs_backend.init(actual_base_gcd=2.46, fight_remaining=12.0)
    baseline = build_training_samples(cs_backend, cs_skill_book, fight)
    cs_backend.init(actual_base_gcd=2.46, fight_remaining=12.0)
    replay_sequence = cs_backend.replay_policy_sequence
    transported = []
    replay_calls = []

    def tracked_sequence(requests, facts, *, fight_duration, policy_action_key):
        frames = replay_sequence(
            requests, facts, fight_duration=fight_duration, policy_action_key=policy_action_key,
        )
        replay_calls.append(len(requests))
        for frame in frames:
            context = frame["context"]
            start, end = context["history_start"], context["history_cursor"]
            lengths = tuple(len(rows) for rows in _history_lists(context))
            assert lengths == (end - start,) * 3
            # 保存数值计数，后续恢复完整前缀不得把观测记录也扩大。
            transported.append((start, end, lengths[0]))
        return frames

    monkeypatch.setattr(cs_backend, "replay_policy_sequence", tracked_sequence)
    incremental = build_training_samples(cs_backend, cs_skill_book, fight, deduplicate_history=True)

    assert incremental == baseline
    assert replay_calls == [len(fight["actions"])]
    assert "ogcd_wait" in incremental["resolved_sequence"]
    assert "high_thunder" in incremental["resolved_sequence"]
    contexts = [sample["context"] for sample in incremental["samples"]]
    assert len(transported) == len(contexts)
    assert transported[0][0] == 0
    assert all(left[1] == right[0] for left, right in pairwise(transported))
    final_rows = len(contexts[-1]["skill_history_context"])
    assert sum(count for _start, _end, count in transported) == final_rows
    assert transported[-1][1] == final_rows
    assert final_rows < sum(len(context["skill_history_context"]) for context in contexts)
    assert all("history_start" not in context for context in contexts)
    assert any(
        metric["cumulative_dot_potency"] > 0
        for context in contexts for metric in context["state_history_context"]["execution_metrics"]
    )
    for old, new in pairwise(contexts):
        for old_rows, new_rows in zip(_history_lists(old), _history_lists(new), strict=True):
            assert old_rows is not new_rows
            assert all(old_row is new_row for old_row, new_row in zip(old_rows, new_rows))


def test_real_native_replay_preserves_queued_cast_overrides_and_supervision_metadata(
    cs_backend, cs_skill_book,
):
    """批量宿主必须保留排队接受、生效时刻和完整监督字段。"""
    fight = _fight_payload(False)
    fight["annotation_status"] = "partial"
    fight["ranking"] = {"percentile": 97.5, "percentile_bucket": "90-100"}
    fight["actions"] = [
        {
            "time_offset": timestamp,
            "request_time_offset": timestamp,
            "action_key": action,
            "actual_cast_seconds": cast_seconds,
            "raw_event_index": 100 + index,
            "quality_labels": [{"reason_id": "regression", "severity": "minor"}],
            "time_gap": gap,
            "anchor": "combat",
            "cast_timing_source": "begincast_duration",
            "request_order_adjustment_seconds": 0.0005,
        }
        for index, (timestamp, action, cast_seconds, gap) in enumerate((
            (0.0, "fire_iii", 3.0, 3.0),
            (2.6, "blizzard_iii", 1.0, 2.6),
            (6.0, "high_thunder", 0.0, 3.4),
            (9.5, "fire_iii", 1.25, 3.5),
        ))
    ]
    outputs = []
    for incremental in (False, True):
        cs_backend.init(actual_base_gcd=2.46, fight_remaining=12.0)
        outputs.append(build_training_samples(
            cs_backend, cs_skill_book, fight, deduplicate_history=incremental,
        ))

    assert outputs[0] == outputs[1]
    real_labels = [
        sample["label"] for sample in outputs[1]["samples"]
        if sample["label"]["action_key"] != "ogcd_wait"
    ]
    assert real_labels[1]["queued"] is True
    assert real_labels[1]["accepted_offset"] == pytest.approx(0.4)
    # 生效可能早于完整读条结束，不能用接受时刻加读条重新推算。
    assert real_labels[1]["accepted_offset"] < real_labels[1]["effect_offset"] < (
        real_labels[1]["accepted_offset"] + real_labels[1]["cast_time_seconds"]
    )
    assert [label["cast_time_seconds"] for label in real_labels] == [3.0, 1.0, 0.0, 1.25]
    assert [label["raw_event_index"] for label in real_labels] == list(range(100, 104))
    assert all(label["quality_labels"] == fight["actions"][0]["quality_labels"] for label in real_labels)


def test_real_native_replay_rejected_frame_keeps_public_error_step_and_reason(cs_backend, cs_skill_book):
    """拒绝的帧仍按 Python 转换层原有步号和文案失败。"""
    fight = _fight_payload(False)
    fight["actions"] = [
        {"time_offset": 0.0, "request_time_offset": 0.0, "action_key": "fire_iii"},
        {"time_offset": 0.1, "request_time_offset": 0.1, "action_key": "fire_iv"},
    ]
    errors = []
    for incremental in (False, True):
        cs_backend.init(actual_base_gcd=2.46, fight_remaining=12.0)
        with pytest.raises(ValueError, match="logged action was rejected") as error:
            build_training_samples(cs_backend, cs_skill_book, fight, deduplicate_history=incremental)
        errors.append(str(error.value))

    assert errors[0] == errors[1]
    assert "step=2, action=fire_iv, request_time=0.1000" in errors[1]


def _shared_history_fight():
    duration = 12.0
    return {
        "fight_id": "shared_history_regression", "job_tag": "black_mage", "duration": duration,
        "scene_context": build_test_scene_context(targetable_tokens=[
            targetable_window_token(0.0, duration, targetable=True, segment_kind="combat"),
        ]),
        "actions": [
            {"time_offset": effect, "request_time_offset": request, "action_key": action,
             "time_gap": gap, "fight_remaining": duration - effect, "anchor": "combat"}
            for effect, request, action, gap in (
                (3.444, 0.0, "fire_iii", 3.444),
                (3.444, 3.444, "high_thunder", 0.0),
                (6.0, 6.0, "blizzard_iii", 2.556),
                (9.5, 9.5, "fire_iii", 3.5),
            )
        ],
    }


def test_deduplicated_real_replay_matches_public_output_and_keeps_bridge_observations_independent(
    cs_backend, cs_skill_book,
):
    """真实含 policy wait 的回放逐值相同，桥接仍返回独立 Python 容器。"""
    fight = _shared_history_fight()
    cs_backend.init(actual_base_gcd=2.46, fight_remaining=12.0)
    baseline = build_training_samples(cs_backend, cs_skill_book, fight)
    cs_backend.init(actual_base_gcd=2.46, fight_remaining=12.0)
    shared = build_training_samples(cs_backend, cs_skill_book, fight, deduplicate_history=True)
    assert shared == baseline
    assert "ogcd_wait" in shared["resolved_sequence"]

    reused_rows = 0
    contexts = [sample["context"] for sample in shared["samples"]]
    for previous, current in pairwise(contexts):
        for previous_rows, current_rows in zip(_history_lists(previous), _history_lists(current), strict=True):
            assert previous_rows is not current_rows
            for old, new in zip(previous_rows, current_rows):
                assert old is new
                reused_rows += 1
    assert reused_rows > 0

    def observe():
        return cs_backend.observe_at(10.0, format="vector", next_observation_timestamp=10.0).context

    first, second = observe(), observe()
    original = deepcopy(second)
    assert first == second
    for first_rows, second_rows in zip(_history_lists(first), _history_lists(second), strict=True):
        assert first_rows and first_rows is not second_rows
        assert first_rows[0] is not second_rows[0]
        first_rows[0]["caller_only"] = True
    first["state_history_context"]["tokens"][0]["player_state"].append(-123.0)
    assert second == original
    assert observe() == original
    assert shared == baseline


def test_public_replay_default_preserves_mutation_isolation_between_samples(cs_backend, cs_skill_book):
    cs_backend.init(actual_base_gcd=2.46, fight_remaining=12.0)
    payload = build_training_samples(cs_backend, cs_skill_book, _shared_history_fight())
    contexts = [sample["context"] for sample in payload["samples"] if sample["context"]["skill_history_context"]]
    assert len(contexts) > 1
    unchanged = deepcopy(contexts[1:])
    for rows in _history_lists(contexts[0]):
        rows[0]["caller_only"] = True
    contexts[0]["state_history_context"]["tokens"][0]["player_state"].append(-123.0)
    assert contexts[1:] == unchanged
