"""自回放与 PPS 共用的绝对时间决策调度。"""

from __future__ import annotations

from ccg_contracts.policy_actions import OGCD_WAIT_ACTION_KEY
from ccg_runtime.engine.backend import decision_clock
from ccg_runtime.scene.state import SceneFactScheduler

DECISION_TIME_EPSILON = 1e-6


def is_gcd_decision(state) -> bool:
    return (
        decision_clock().gcd_request_delay(state.context["gcd_remaining_seconds"])
        == 0.0
    )


class DecisionScheduler:
    """把动作占用和 scene 边界推进统一委托给状态机的绝对时间接口。"""

    def __init__(
        self,
        backend,
        scene: SceneFactScheduler | None = None,
        *,
        stage: str = "inference",
    ):
        self._backend = backend
        self._scene = scene
        self.clock = decision_clock(stage)

    def observe_at(self, timestamp: float):
        # 场景按边界逐批提交，确保同戳外部事实先于内部事件结算。
        if self._scene is not None:
            self._scene.sync_through(self._backend, timestamp)
        return self._backend.observe_at(timestamp)

    def step(
        self,
        state,
        action: str | None,
        *,
        end_time: float | None = None,
        actual_cast_seconds: float | None = None,
    ):
        """提交一次动作并推进到下一次观测。无合法动作时只推进时间。"""
        now = state.timestamp
        remaining = state.context["gcd_remaining_seconds"]
        if action is None:
            target = self.clock.next_without_action(
                now,
                remaining,
                state.next_scheduled_event_time,
                self._scene.next_event_after(now) if self._scene is not None else None,
                end_time if self._scene is not None else None,
            )
            if target is None:
                raise RuntimeError(
                    "live state has no legal action and no future time event"
                )
        elif action == OGCD_WAIT_ACTION_KEY:
            delay = self.clock.gcd_request_delay(remaining)
            if delay == 0.0:
                raise RuntimeError("selected ogcd_wait while GCD is already ready")
            target = now + delay
            self._backend.record_policy_action(now, action)
        else:
            result = self._backend.submit_action(
                now, action, actual_cast_seconds=actual_cast_seconds
            )
            if not result.accepted or result.accepted_timestamp is None:
                raise RuntimeError(f"action rejected: {action} ({result.reason})")
            if end_time is not None and result.accepted_timestamp >= end_time:
                return self.observe_at(end_time)
            state = self.observe_at(result.accepted_timestamp)
            target = self.clock.after_action(
                state.timestamp,
                state.context["cast_remaining_seconds"],
                state.context["gcd_remaining_seconds"],
                result.is_gcd,
            )
        return self.observe_at(
            min(target, end_time) if end_time is not None else target
        )
