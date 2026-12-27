"""按场景时长推进单场基准战斗并读取已结算威力。"""

from __future__ import annotations

import math
from collections.abc import Generator
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ccg_contracts.game import load_project_config
from ccg_contracts.policy_actions import OGCD_WAIT_ACTION_KEY
from ccg_contracts.scene import SLIDECAST_WINDOW_SECONDS
from ccg_runtime.engine.scheduler import DecisionScheduler
from ccg_runtime.scene.state import SceneFactScheduler

if TYPE_CHECKING:
    from ccg_kernels.pytorch.backend import torch
    from ccg_models_inference.policy import InferenceTrajectory, PolicyInference
    from ccg_runtime.engine.backend import InProcessBackend, InProcessEngine
    from ccg_runtime.engine.types import ObservationResult

    from .inputs import BenchmarkBatchEncoder
    from .suite import BenchmarkCase


@dataclass(frozen=True)
class RecoveryAction:
    timestamp: float
    action: str
    preferred_action: str
    preferred_is_legal: bool


@dataclass(frozen=True)
class OpeningRecovery:
    timestamp: float
    mp: int
    astral_soul: int | None
    actions: tuple[RecoveryAction, ...]


@dataclass(frozen=True)
class RolloutResult:
    base_gcd_seconds: float
    total_potency: float
    pps: float
    ppcd: float
    opening_recovery: OpeningRecovery | None


@dataclass(frozen=True)
class DecisionRequest:
    batch: dict[str, torch.Tensor]
    legal_actions: list[bool]
    record_preferred: bool
    trajectory: InferenceTrajectory


def _total_potency(state: ObservationResult) -> float:
    metrics = state.context["execution_metrics"]
    return float(metrics["cumulative_potency"]) + float(metrics["cumulative_dot_potency"])


class _ScoreBoundaryScheduler(DecisionScheduler):
    def __init__(self, backend: InProcessBackend, scene: SceneFactScheduler, *, has_prepull: bool):
        super().__init__(backend, scene)
        self.prepull_potency = None if has_prepull else 0.0

    def observe_at(self, timestamp: float):
        if timestamp >= 0.0 and self.prepull_potency is None:
            # 截止到 0 之前读一次基线，保留正好在 0 秒结算的威力。
            self.prepull_potency = _total_potency(super().observe_at(math.nextafter(0.0, -math.inf)))
        return super().observe_at(timestamp)


def rollout_requests(
    policy: PolicyInference,
    engine: InProcessEngine,
    case: BenchmarkCase,
    *,
    base_gcd_seconds: float,
    encoder: BenchmarkBatchEncoder,
) -> Generator[DecisionRequest, tuple[int, int | None] | None, RolloutResult]:
    """每次需要策略决策时交出单场张量，收到选技结果后继续。"""
    scene = SceneFactScheduler(case.scene_context)
    action_keys = policy.data_spec.action_keys
    prepull_seconds = case.prepull_seconds
    duration_seconds = case.duration_seconds
    opening_actions = case.opening_actions
    if not math.isfinite(prepull_seconds) or prepull_seconds < 0.0:
        raise ValueError("benchmark prepull_seconds must be finite and non-negative")
    for action in opening_actions:
        if action == OGCD_WAIT_ACTION_KEY or action not in action_keys:
            raise ValueError(f"invalid benchmark opening action: {action!r}")
    if prepull_seconds:
        if not opening_actions or not policy.data_spec.action_is_gcd[action_keys.index(opening_actions[0])]:
            raise ValueError("benchmark prepull requires a GCD as the first opening action")
        nominal_gcd = load_project_config(job_tag=engine.job_tag).system.skill_table_base_gcd
        # 预读按技能表读条缩放，保留引擎固定的滑步时长和结算时点。
        prepull_seconds = max(
            0.0, (prepull_seconds + SLIDECAST_WINDOW_SECONDS) * base_gcd_seconds / nominal_gcd
            - SLIDECAST_WINDOW_SECONDS,
        )
    inputs = encoder.new_scene(scene)
    trajectory = policy.new_trajectory()
    with engine.create_backend(
        max_history=None, actual_base_gcd=base_gcd_seconds,
        initial_timestamp=-prepull_seconds, fight_remaining=duration_seconds + prepull_seconds,
    ) as backend:
        scheduler = _ScoreBoundaryScheduler(backend, scene, has_prepull=bool(prepull_seconds))
        state = scheduler.observe_at(-prepull_seconds)

        def advance(action: str | None) -> None:
            nonlocal state
            now = state.timestamp
            state = scheduler.step(state, action, end_time=duration_seconds)
            if state.timestamp <= now:
                raise RuntimeError(f"benchmark decision did not advance past {now} seconds")

        opening = iter(opening_actions)
        pending_action = next(opening, None)
        handoff = None
        recovery_actions: list[RecoveryAction] = []
        while state.timestamp < duration_seconds:
            now = state.timestamp
            canonical = backend.observe_vector_delta_at(now, after_sequence=inputs.history_cursor).context
            legal = encoder.legal_actions(canonical)
            if pending_action is not None:
                if not legal[action_keys.index(pending_action)]:
                    advance(None)
                    continue
                action_count = backend.statistics()["action_history_count"]
                advance(pending_action)
                if backend.statistics()["action_history_count"] <= action_count:
                    raise RuntimeError(f"benchmark opening action did not settle: {pending_action}")
                pending_action = next(opening, None)
                if pending_action is None:
                    if state.timestamp < 0.0:
                        state = scheduler.observe_at(0.0)
                    handoff = state
                continue

            if not any(legal):
                advance(None)
                continue
            request = DecisionRequest(
                inputs.build(canonical), legal,
                handoff is not None and len(recovery_actions) < 24, trajectory,
            )
            selected_index, preferred_index = yield request
            action = action_keys[selected_index]
            track = preferred_index is not None and action != OGCD_WAIT_ACTION_KEY
            action_count = backend.statistics()["action_history_count"] if track else None
            advance(action)
            if track and backend.statistics()["action_history_count"] > action_count:
                recovery_actions.append(RecoveryAction(
                    now, action, action_keys[preferred_index], legal[preferred_index],
                ))

        if pending_action is not None:
            raise RuntimeError(f"benchmark opening action was not executed: {pending_action}")
        recovery = None
        if handoff is not None:
            astral_soul = handoff.context.get("astral_soul")
            recovery = OpeningRecovery(
                handoff.timestamp, int(handoff.context["mp"]),
                None if astral_soul is None else int(astral_soul), tuple(recovery_actions),
            )
        assert scheduler.prepull_potency is not None
        potency = _total_potency(state) - scheduler.prepull_potency
        pps = potency / duration_seconds
        return RolloutResult(base_gcd_seconds, potency, pps, pps * base_gcd_seconds, recovery)
