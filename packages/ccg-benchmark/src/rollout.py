"""按场景时长推进单场基准战斗并读取已结算威力。"""

from __future__ import annotations

import math
from collections.abc import Generator
from contextlib import closing
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ccg_contracts.output import ACTION_KEYS_KEY, ACTION_LEGAL_MASK_KEY
from ccg_contracts.policy_actions import OGCD_WAIT_ACTION_KEY
from ccg_kernels.pytorch.backend import torch
from ccg_runtime.engine.scheduler import DecisionScheduler
from ccg_runtime.scene.state import SceneFactScheduler

from .inputs import BenchmarkBatchEncoder, BenchmarkInputs

if TYPE_CHECKING:
    from ccg_models_inference.policy import InferenceTrajectory, PolicyInference
    from ccg_runtime.engine.backend import InProcessBackend, InProcessEngine
    from ccg_runtime.engine.types import ObservationResult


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
    total_potency: float
    opening_recovery: OpeningRecovery | None


@dataclass(frozen=True)
class DecisionRequest:
    batch: dict[str, torch.Tensor]
    legal_mask: torch.Tensor
    record_preferred: bool
    trajectory: InferenceTrajectory


def select_actions(
    policy: PolicyInference, encoder: BenchmarkBatchEncoder, requests: list[DecisionRequest],
) -> list[tuple[int, int | None]]:
    """一次推理和一次回传，为每场选择合法动作并按需记录原始首选。"""
    logits = policy.raw_logits(
        encoder.encode([request.batch for request in requests]),
        trajectories=[request.trajectory for request in requests],
    )
    legal = torch.cat([request.legal_mask for request in requests], dim=0)
    selected = logits.masked_fill(~legal.to(logits.device, non_blocking=True), -torch.inf).argmax(dim=1)
    if any(request.record_preferred for request in requests):
        selected_indices, preferred_indices = torch.stack((selected, logits.argmax(dim=1))).tolist()
    else:
        selected_indices = selected.tolist()
        preferred_indices = [None] * len(requests)
    actions = []
    for row, (request, selected_index, preferred) in enumerate(
        zip(requests, selected_indices, preferred_indices, strict=True),
    ):
        if not legal[row, selected_index]:
            # 有效动作全部为负无穷时，保留合法子集首列的 argmax 语义。
            selected_index = int(legal[row].nonzero(as_tuple=True)[0][0])
        actions.append((selected_index, preferred if request.record_preferred else None))
    return actions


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


def rollout(
    policy: PolicyInference,
    engine: InProcessEngine,
    *,
    duration_seconds: float,
    base_gcd_seconds: float,
    scene_context: dict[str, object],
    opening_actions: tuple[str, ...] = (),
    prepull_seconds: float = 0.0,
) -> RolloutResult:
    """执行强制开场，再以合法 Top-1 推进，统计 0 至截止时刻的威力。"""
    encoder = BenchmarkBatchEncoder(policy)
    with closing(rollout_requests(
        policy, engine, duration_seconds=duration_seconds, base_gcd_seconds=base_gcd_seconds,
        scene_context=scene_context, opening_actions=opening_actions, prepull_seconds=prepull_seconds,
    )) as requests:
        choice = None
        while True:
            try:
                request = requests.send(choice)
            except StopIteration as result:
                return result.value
            choice, = select_actions(policy, encoder, [request])


def rollout_requests(
    policy: PolicyInference,
    engine: InProcessEngine,
    *,
    duration_seconds: float,
    base_gcd_seconds: float,
    scene_context: dict[str, object],
    opening_actions: tuple[str, ...] = (),
    prepull_seconds: float = 0.0,
) -> Generator[DecisionRequest, tuple[int, int | None] | None, RolloutResult]:
    """每次需要策略决策时交出单场张量，收到选技结果后继续。"""
    scene = SceneFactScheduler(scene_context)
    action_keys = policy.data_spec.action_keys
    if not math.isfinite(prepull_seconds) or prepull_seconds < 0.0:
        raise ValueError("benchmark prepull_seconds must be finite and non-negative")
    for action in opening_actions:
        if action == OGCD_WAIT_ACTION_KEY or action not in action_keys:
            raise ValueError(f"invalid benchmark opening action: {action!r}")
    if prepull_seconds and (
        not opening_actions or not policy.data_spec.action_is_gcd[action_keys.index(opening_actions[0])]
    ):
        raise ValueError("benchmark prepull requires a GCD as the first opening action")
    inputs = BenchmarkInputs(policy, scene)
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

        for opening_action in opening_actions:
            opening_index = action_keys.index(opening_action)
            while state.timestamp < duration_seconds:
                canonical = backend.observe_at(state.timestamp, format="vector").context
                if tuple(canonical[ACTION_KEYS_KEY]) != action_keys:
                    raise ValueError("live action order differs from checkpoint action order")
                if canonical[ACTION_LEGAL_MASK_KEY][opening_index]:
                    action_count = backend.statistics()["action_history_count"]
                    advance(opening_action)
                    if backend.statistics()["action_history_count"] <= action_count:
                        raise RuntimeError(f"benchmark opening action did not settle: {opening_action}")
                    break
                advance(None)
            else:
                raise RuntimeError(f"benchmark opening action was not executed: {opening_action}")

        if state.timestamp < 0.0:
            state = scheduler.observe_at(0.0)
        handoff = state if opening_actions else None
        recovery_actions: list[RecoveryAction] = []
        while state.timestamp < duration_seconds:
            now = state.timestamp
            canonical = backend.observe_vector_delta_at(now, after_sequence=inputs.history_cursor).context
            batch, legal_mask = inputs.build(canonical)
            action = None
            preferred_index = None
            if bool(legal_mask.any()):
                request = DecisionRequest(
                    batch, legal_mask, handoff is not None and len(recovery_actions) < 24, trajectory,
                )
                selected_index, preferred_index = yield request
                action = action_keys[selected_index]
            track = preferred_index is not None and action != OGCD_WAIT_ACTION_KEY
            action_count = backend.statistics()["action_history_count"] if track else None
            advance(action)
            if track and backend.statistics()["action_history_count"] > action_count:
                recovery_actions.append(RecoveryAction(
                    now, action, action_keys[preferred_index], bool(legal_mask[0, preferred_index]),
                ))

        recovery = None
        if handoff is not None:
            astral_soul = handoff.context.get("astral_soul")
            recovery = OpeningRecovery(
                handoff.timestamp, int(handoff.context["mp"]),
                None if astral_soul is None else int(astral_soul), tuple(recovery_actions),
            )
        assert scheduler.prepull_potency is not None
        return RolloutResult(_total_potency(state) - scheduler.prepull_potency, recovery)
