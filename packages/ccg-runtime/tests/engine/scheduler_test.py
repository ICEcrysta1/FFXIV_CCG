"""回放决策调度测试。"""

from types import SimpleNamespace

import pytest
from ccg_runtime.engine.scheduler import DecisionScheduler, is_gcd_decision
from ccg_runtime.engine.types import DecisionObservation


class Timeline:
    def __init__(self, *, gcd_ready=2.5, cast_end=0.0):
        self.gcd_ready = gcd_ready
        self.cast_end = cast_end
        self.advances = []

    def submit_action(self, timestamp, action, **kwargs):
        return SimpleNamespace(
            accepted=True,
            accepted_timestamp=max(timestamp, 1.0) if action == "queued" else timestamp,
            is_gcd=action != "ogcd",
        )

    def observe_decision_at(self, timestamp):
        self.advances.append(timestamp)
        return DecisionObservation(
            timestamp=timestamp,
            next_scheduled_event_time=None,
            gcd_remaining_seconds=max(0, self.gcd_ready - timestamp),
            weave_window_seconds=max(0, self.gcd_ready - timestamp),
            cast_remaining_seconds=max(0, self.cast_end - timestamp),
            total_potency=0.0,
        )


@pytest.mark.parametrize(
    "cast_end,gcd_ready,expected,weave",
    [
        (0.0, 2.5, 0.60, True),
        (1.0, 2.5, 1.05, True),
        (2.0, 2.5, 2.05, True),
        (2.3, 2.5, 2.45, False),
        (2.5, 2.5, 2.55, False),
        (3.5, 2.5, 3.55, False),
        (1.65, 2.5, 1.70, True),
    ],
)
def test_gcd_completion_reserves_two_intervals(cast_end, gcd_ready, expected, weave):
    timeline = Timeline(gcd_ready=gcd_ready, cast_end=cast_end)
    scheduler = DecisionScheduler(timeline)
    state = scheduler.step(
        timeline.observe_decision_at(0),
        "gcd",
    )
    assert state.timestamp == pytest.approx(expected, abs=1e-12)
    assert is_gcd_decision(state) is not weave


def test_ogcd_waits_one_interval_then_checks_room_for_next():
    timeline = Timeline(gcd_ready=1.0)
    scheduler = DecisionScheduler(timeline)
    first = scheduler.step(
        timeline.observe_decision_at(0),
        "ogcd",
    )
    assert first.timestamp == pytest.approx(0.5, abs=1e-12)
    assert not is_gcd_decision(first)
    second = scheduler.step(
        first,
        "ogcd",
    )
    assert second.timestamp == first.timestamp + 0.5
    assert is_gcd_decision(second)


def test_queued_gcd_observes_cast_after_acceptance_and_respects_end_time():
    timeline = Timeline(gcd_ready=4.0, cast_end=3.0)
    scheduler = DecisionScheduler(timeline)
    state = scheduler.step(
        timeline.observe_decision_at(0.95),
        "queued",
        end_time=2.0,
    )
    assert state.timestamp == 2.0
    assert timeline.advances == [0.95, 1.0, 2.0]


def test_scene_facts_are_synchronized_before_advancing_across_boundary():
    timeline = Timeline()
    calls = []

    class Scene:
        def sync_through(self, backend, timestamp):
            calls.append((timestamp, list(backend.advances)))

    scheduler = DecisionScheduler(timeline, Scene())
    scheduler.observe_at(0)
    assert scheduler.observe_at(2.0).timestamp == 2.0
    assert timeline.advances == [0.0, 2.0]
    assert calls == [(0.0, []), (2.0, [0.0])]


def test_no_weave_candidate_advances_to_gcd_request_then_next_event():
    timeline = Timeline()
    scheduler = DecisionScheduler(timeline)
    state = scheduler.step(timeline.observe_decision_at(0.05), None)
    assert state.timestamp == pytest.approx(2.45)
    state = scheduler.step(state, None)
    assert state.timestamp == pytest.approx(2.5)
    with pytest.raises(RuntimeError, match="no legal action"):
        scheduler.step(state, None)


@pytest.mark.parametrize("request_time", [0.1, 1.7])
def test_scene_fp64_boundary_below_decision_epsilon_still_advances(request_time):
    import math

    from ccg_contracts.scene import FORCED_MOVEMENT_CONTEXT_KEY
    from ccg_runtime.scene.state import SceneFactScheduler

    boundary = math.nextafter(request_time, math.inf)
    assert 0.0 < boundary - request_time < 1e-6
    facts = SceneFactScheduler(
        {
            FORCED_MOVEMENT_CONTEXT_KEY: {
                "feature_keys": ["start_offset_seconds", "end_offset_seconds"],
                "tokens": [[boundary, request_time + 3.0]],
            }
        }
    )
    timeline = Timeline(gcd_ready=0.0)
    batches = []

    def apply_batch(events):
        batches.append((events, list(timeline.advances)))
        return SimpleNamespace(accepted=True)

    timeline.apply_external_events = apply_batch
    scheduler = DecisionScheduler(timeline, facts)
    state = scheduler.observe_at(request_time)
    result = scheduler.step(state, None)
    assert result is not None
    assert result.timestamp == boundary
    assert batches[-1][0][0]["event_kind"] == "movement_changed"
    assert batches[-1][0][0]["value"] is True
    assert batches[-1][1] == [request_time]
    assert timeline.advances == [request_time, boundary]
    # 再推进完整区间，不会反复卡在同一未消费场景边界。
    result = scheduler.observe_at(result.timestamp + 1.0)
    assert result.timestamp == boundary + 1.0
    assert len(batches) == 2


def test_replay_event_timeline_advances_action_completion_and_gcd_window(cs_backend):
    cs_backend.init(initial_timestamp=0.0)
    scheduler = DecisionScheduler(cs_backend)
    initial = scheduler.observe_at(0.0)
    after_swiftcast = scheduler.step(initial, "swiftcast")
    assert after_swiftcast.timestamp == 0.5

    after_gcd = scheduler.step(after_swiftcast, "fire_iii")
    assert after_gcd.timestamp == pytest.approx(1.10, abs=1e-12)
    assert after_gcd.gcd_remaining_seconds == pytest.approx(
        3.0 - after_gcd.timestamp
    )

    after_ogcd = scheduler.step(after_gcd, "amplifier")
    assert after_ogcd.timestamp - after_gcd.timestamp == pytest.approx(0.50, abs=1e-12)
    assert after_ogcd.gcd_remaining_seconds == pytest.approx(
        3.0 - after_ogcd.timestamp
    )

    after_window = scheduler.step(after_ogcd, "ogcd_wait")
    assert after_window.timestamp == pytest.approx(2.95)
    assert is_gcd_decision(after_window)
