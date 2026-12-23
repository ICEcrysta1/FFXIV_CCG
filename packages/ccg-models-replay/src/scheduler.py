"""自回放与 PPG 共用的绝对时间决策调度。"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

from ccg_runtime.state_machine_types import TimelinePoint

from common.configuration.yaml import load_yaml_mapping
from common.game.config import DEFAULT_CONFIG_PATH

DECISION_TIME_EPSILON = 1e-6


@dataclass(frozen=True)
class DecisionTiming:
    post_gcd_delay_seconds: float
    gcd_request_lead_seconds: float
    ogcd_interval_seconds: float


@lru_cache(maxsize=1)
def decision_timing() -> DecisionTiming:
    """调用方时序只读取 YAML；状态机不模拟动画锁。"""
    config = load_yaml_mapping(DEFAULT_CONFIG_PATH)
    values = config["decision_timing"]
    timing = DecisionTiming(**{key: float(values[key]) for key in DecisionTiming.__dataclass_fields__})
    if any(not math.isfinite(value) or value < 0 for value in vars(timing).values()):
        raise ValueError("decision_timing values must be finite and nonnegative")
    if timing.ogcd_interval_seconds <= 0:
        raise ValueError("ogcd_interval_seconds must be positive")
    if timing.gcd_request_lead_seconds > float(config["engine_timing"]["action_queue_window_seconds"]):
        raise ValueError("gcd_request_lead_seconds exceeds action queue window")
    return timing


def gcd_request_delay(state) -> float:
    return max(0.0, state.context["gcd_remaining_seconds"] - decision_timing().gcd_request_lead_seconds)


def is_gcd_decision(gcd_remaining: float) -> bool:
    return float(gcd_remaining) <= decision_timing().gcd_request_lead_seconds + DECISION_TIME_EPSILON


class DecisionScheduler:
    """把动作占用和 scene 边界推进统一委托给状态机的绝对时间接口。"""

    def __init__(self, backend, observer: Callable[[float], object], scene_provider=None):
        self._backend = backend
        self._observer = observer
        self._scene_provider = scene_provider

    def _sync_scene(self, state):
        sync_state = getattr(self._scene_provider, "sync_state", None)
        if callable(sync_state):
            sync_state(state)
        return state

    def _next_scene_event_after(self, timestamp: float) -> float | None:
        resolver = getattr(self._scene_provider, "next_state_event_after", None)
        return None if not callable(resolver) else resolver(timestamp)

    def advance_by(
        self,
        state,
        seconds: float,
        *,
        interrupt_on_scene_event: bool = False,
        end_time: float | None = None,
    ):
        """按绝对时间推进，必要时在 scene 边界重新同步外部事实。"""
        state = self._sync_scene(state)
        remaining = max(0.0, float(seconds))
        while remaining > 0.0:
            next_scene_event = self._next_scene_event_after(state.timestamp)
            step = remaining
            if next_scene_event is not None:
                step = min(step, max(0.0, float(next_scene_event) - state.timestamp))
            if end_time is not None:
                step = min(step, max(0.0, float(end_time) - state.timestamp))
            if step <= 0.0:
                break
            target_time = state.timestamp + step
            if target_time <= state.timestamp:
                break
            # 外部事实与同戳内部事件共用时间线排序；先挂载 scene 事实，
            # 再推进到边界，才能让外部事实按 ExternalScene 优先级生效。
            if (
                next_scene_event is not None
                and target_time == float(next_scene_event)
            ):
                self._sync_scene(TimelinePoint(target_time, None))
            point = self._backend.advance_to(target_time)
            state = self._observer(point.timestamp)
            remaining -= step
            state = self._sync_scene(state)
            if (
                interrupt_on_scene_event
                and next_scene_event is not None
                and state.timestamp == float(next_scene_event)
                and remaining > DECISION_TIME_EPSILON
            ):
                break
        return state

    def advance_submitted_action(
        self,
        state,
        submission,
        *,
        action_kind: str,
        end_time: float | None = None,
    ):
        """从提交结果计算动作占用并推进到下一个决策时刻。"""
        accepted_timestamp = submission.accepted_timestamp
        if accepted_timestamp is None:
            return state
        if accepted_timestamp > state.timestamp + DECISION_TIME_EPSILON:
            state = self.advance_by(
                state,
                accepted_timestamp - state.timestamp,
                end_time=end_time,
            )
        else:
            # 排队动作已在推进到接受时刻后观测，即时动作在这里刷新读条锁。
            state = self._observer(state.timestamp)
        if end_time is not None and state.timestamp >= end_time - DECISION_TIME_EPSILON:
            return state
        state = self._sync_scene(state)
        timing = decision_timing()
        if action_kind == "gcd":
            # 使用完整读条剩余时间，不由提前生效时间反推读条。
            occupancy = state.context["cast_remaining_seconds"] + timing.post_gcd_delay_seconds
        else:
            occupancy = timing.ogcd_interval_seconds
        state = self.advance_by(state, occupancy, end_time=end_time)
        # 首次插入预留两段动画间隔；后续插入只需留足下一段间隔。
        reserve = timing.ogcd_interval_seconds * (2 if action_kind == "gcd" else 1)
        if state.context["gcd_remaining_seconds"] > reserve + DECISION_TIME_EPSILON:
            return state
        return self.advance_by(state, gcd_request_delay(state), end_time=end_time)

    def advance_to_next_decision(self, state, *, end_time=None):
        """无动作时跳到下一真实事件；插入阶段直接让出剩余 GCD 窗口。"""
        delay = gcd_request_delay(state)
        if delay <= DECISION_TIME_EPSILON:
            times = [state.next_scheduled_event_time,
                     self._next_scene_event_after(state.timestamp)]
            if state.context["gcd_remaining_seconds"] > DECISION_TIME_EPSILON:
                times.append(state.timestamp + state.context["gcd_remaining_seconds"])
            # 场景 FP32 端点可能只比 double 请求晚几个纳秒，仍是尚未消费的真实事件。
            future = [float(value) - state.timestamp for value in times
                      if value is not None and float(value) > state.timestamp]
            if not future:
                return None
            delay = min(future)
        result = self.advance_by(state, delay, end_time=end_time)
        return result if result.timestamp > state.timestamp else None
