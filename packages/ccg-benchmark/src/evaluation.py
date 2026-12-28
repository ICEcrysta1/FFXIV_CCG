"""运行场景并按类别汇总每个基础 GCD 时长的威力。"""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from itertools import islice
from statistics import fmean
from typing import TYPE_CHECKING

from ccg_config.json import json_payload_sha256
from ccg_config.project import load_root_dotenv, resolve_env_int
from ccg_kernels.pytorch.backend import torch
from ccg_runtime.engine.backend import MAX_QUEUE_CAPACITY, InProcessEngine

from .inputs import BenchmarkBatchEncoder
from .rollout import DecisionRequest, OpeningRecovery, RolloutResult, rollout_requests
from .suite import BenchmarkCase, BenchmarkSuite, load_suite

if TYPE_CHECKING:
    from ccg_models_inference.policy import PolicyInference


@dataclass(frozen=True)
class CaseResult:
    id: str
    duration_seconds: float
    total_potency: float
    pps: float
    ppcd: float
    opening_recovery: dict[float, OpeningRecovery] | None


@dataclass(frozen=True)
class CategoryResult:
    id: str
    description: str
    weight: float
    ppcd: float
    cases: tuple[CaseResult, ...]


@dataclass(frozen=True)
class BenchmarkResult:
    suite_version: int
    job_tag: str
    ppcd: float
    categories: tuple[CategoryResult, ...]


def resolve_benchmark_batch_size(batch_size: int | None = None) -> int:
    if batch_size is None:
        load_root_dotenv()
        batch_size = resolve_env_int("BENCHMARK_BATCH_SIZE", default=1)
    if type(batch_size) is not int or not 1 <= batch_size <= MAX_QUEUE_CAPACITY:
        raise ValueError(f"BENCHMARK_BATCH_SIZE must be an integer between 1 and {MAX_QUEUE_CAPACITY}")
    return batch_size


def benchmark_fingerprint(suite: BenchmarkSuite, *, device: str, precision: str, batch_size: int) -> str:
    return json_payload_sha256({
        "suite": asdict(suite), "device": device, "precision": precision, "batch_size": batch_size,
        "trajectory_kv": True,
    })


@dataclass
class _ActiveRollout:
    index: int
    base_gcd_seconds: float
    rollout: Generator[DecisionRequest, tuple[int, int | None] | None, RolloutResult]
    request: DecisionRequest


def _select_actions(
    policy: PolicyInference, encoder: BenchmarkBatchEncoder, requests: list[DecisionRequest],
) -> list[tuple[int, int | None]]:
    logits = policy.raw_logits(
        encoder.encode([request.batch for request in requests]),
        trajectories=[request.trajectory for request in requests],
    ).cpu()
    legal = torch.tensor([request.legal_actions for request in requests], dtype=torch.bool, device="cpu")
    selected_indices = logits.masked_fill(~legal, -torch.inf).argmax(dim=1).tolist()
    if any(request.record_preferred for request in requests):
        preferred_indices = logits.argmax(dim=1).tolist()
    else:
        preferred_indices = [None] * len(requests)
    actions = []
    for request, selected_index, preferred in zip(requests, selected_indices, preferred_indices, strict=True):
        if not request.legal_actions[selected_index]:
            # 合法动作全是负无穷时，仍按合法子集的列顺序取首项。
            selected_index = request.legal_actions.index(True)
        actions.append((selected_index, preferred if request.record_preferred else None))
    return actions


@torch.inference_mode()
def rollout_cases(
    policy: PolicyInference,
    engine: InProcessEngine,
    cases: tuple[BenchmarkCase, ...],
    base_gcd_seconds: tuple[float, ...],
    batch_size: int,
    *,
    encoder: BenchmarkBatchEncoder,
    on_progress: Callable[[int, int], None] | None = None,
    on_decision: Callable[[int, float, DecisionRequest, int], None] | None = None,
) -> tuple[tuple[RolloutResult, ...], ...]:
    """按输入的场景和 GCD 顺序返回回放结果，推进前可读取当步决策。"""
    waiting = ((index, case, gcd) for index, case in enumerate(cases) for gcd in base_gcd_seconds)
    completed: list[dict[float, RolloutResult]] = [{} for _ in cases]
    finished_cases = 0

    def advance(
        index: int,
        gcd: float,
        rollout: Generator[DecisionRequest, tuple[int, int | None] | None, RolloutResult],
        choice: tuple[int, int | None] | None,
    ) -> _ActiveRollout | None:
        nonlocal finished_cases
        try:
            return _ActiveRollout(index, gcd, rollout, rollout.send(choice))
        except StopIteration as stopped:
            result: RolloutResult = stopped.value
            scored = completed[index]
            scored[result.base_gcd_seconds] = result
            if len(scored) == len(base_gcd_seconds):
                finished_cases += 1
                if on_progress is not None:
                    on_progress(finished_cases, len(cases))
            return None

    def start_next(stack: ExitStack) -> _ActiveRollout | None:
        for index, case, gcd in waiting:
            rollout = rollout_requests(policy, engine, case, base_gcd_seconds=gcd, encoder=encoder)
            stack.callback(rollout.close)
            if (active := advance(index, gcd, rollout, None)) is not None:
                return active
        return None

    with ExitStack() as stack:
        active = [case for _ in range(batch_size) if (case := start_next(stack)) is not None]
        while active:
            choices = _select_actions(policy, encoder, [case.request for case in active])
            next_batch = []
            for case, choice in zip(active, choices, strict=True):
                if on_decision is not None:
                    on_decision(case.index, case.base_gcd_seconds, case.request, choice[0])
                following = advance(case.index, case.base_gcd_seconds, case.rollout, choice) or start_next(stack)
                if following is not None:
                    next_batch.append(following)
            active = next_batch
    return tuple(tuple(scored[gcd] for gcd in base_gcd_seconds) for scored in completed)


def _score_cases(
    policy: PolicyInference,
    engine: InProcessEngine,
    cases: tuple[BenchmarkCase, ...],
    base_gcd_seconds: tuple[float, ...],
    batch_size: int,
    on_progress: Callable[[int, int], None] | None,
) -> tuple[CaseResult, ...]:
    rollouts = rollout_cases(
        policy, engine, cases, base_gcd_seconds, batch_size,
        encoder=BenchmarkBatchEncoder(policy), on_progress=on_progress,
    )
    results = []
    for case, runs in zip(cases, rollouts, strict=True):
        recovery = {run.base_gcd_seconds: run.opening_recovery for run in runs if run.opening_recovery is not None}
        results.append(CaseResult(
            case.id, case.duration_seconds,
            fmean(run.total_potency for run in runs), fmean(run.pps for run in runs),
            fmean(run.ppcd for run in runs), recovery or None,
        ))
    return tuple(results)


def evaluate(
    policy: PolicyInference,
    suite: BenchmarkSuite | None = None,
    *,
    batch_size: int | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> BenchmarkResult:
    """合批执行各场景的 GCD 档位，先求场景均分再按类别加权。"""
    batch_size = resolve_benchmark_batch_size(batch_size)
    suite = load_suite() if suite is None else suite
    job_tag = policy.data_spec.job_tag
    included = suite.categories_for_job(job_tag)
    if not any(category.weight > 0 for category in included):
        raise ValueError(f"benchmark suite has no scored category for {job_tag}")
    cases = tuple(case for category in included for case in category.cases)
    batch_size = min(batch_size, len(cases) * len(suite.base_gcd_seconds))
    if on_progress is not None:
        on_progress(0, len(cases))
    with InProcessEngine(job_tag, capacity=batch_size) as engine:
        results = iter(_score_cases(policy, engine, cases, suite.base_gcd_seconds, batch_size, on_progress))
    categories = []
    for category in included:
        scored = tuple(islice(results, len(category.cases)))
        categories.append(CategoryResult(
            category.id, category.description, category.weight,
            fmean(case.ppcd for case in scored), scored,
        ))
    ppcd = fmean((category.ppcd for category in categories), (category.weight for category in categories))
    return BenchmarkResult(suite.version, job_tag, ppcd, tuple(categories))
