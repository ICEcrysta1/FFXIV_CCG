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
from ccg_runtime.engine.backend import MAX_QUEUE_CAPACITY, InProcessEngine

from .inputs import BenchmarkBatchEncoder
from .rollout import DecisionRequest, RolloutResult, rollout_requests, select_actions
from .suite import BenchmarkCase, BenchmarkSuite, load_suite

if TYPE_CHECKING:
    from ccg_models_inference.policy import PolicyInference

    from .rollout import OpeningRecovery


@dataclass(frozen=True)
class CaseResult:
    id: str
    duration_seconds: float
    base_gcd_seconds: float
    total_potency: float
    pps: float
    ppcd: float
    opening_recovery: OpeningRecovery | None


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


def _case_result(case: BenchmarkCase, result: RolloutResult) -> CaseResult:
    pps = result.total_potency / case.duration_seconds
    return CaseResult(
        case.id, case.duration_seconds, case.base_gcd_seconds,
        result.total_potency, pps, pps * case.base_gcd_seconds, result.opening_recovery,
    )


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
class _ActiveCase:
    index: int
    rollout: Generator[DecisionRequest, tuple[int, int | None] | None, RolloutResult]
    request: DecisionRequest


def _score_cases(
    policy: PolicyInference,
    engine: InProcessEngine,
    cases: tuple[BenchmarkCase, ...],
    batch_size: int,
    on_progress: Callable[[int, int], None] | None,
) -> tuple[CaseResult, ...]:
    encoder = BenchmarkBatchEncoder(policy)
    waiting = iter(enumerate(cases))
    completed: dict[int, CaseResult] = {}

    def advance(
        index: int,
        rollout: Generator[DecisionRequest, tuple[int, int | None] | None, RolloutResult],
        choice: tuple[int, int | None] | None,
    ) -> _ActiveCase | None:
        try:
            return _ActiveCase(index, rollout, rollout.send(choice))
        except StopIteration as stopped:
            completed[index] = _case_result(cases[index], stopped.value)
            if on_progress is not None:
                on_progress(len(completed), len(cases))
            return None

    def start_next(stack: ExitStack) -> _ActiveCase | None:
        for index, case in waiting:
            rollout = rollout_requests(
                policy, engine, duration_seconds=case.duration_seconds,
                base_gcd_seconds=case.base_gcd_seconds, scene_context=case.scene_context,
                opening_actions=case.opening_actions, prepull_seconds=case.prepull_seconds,
            )
            stack.callback(rollout.close)
            if (active := advance(index, rollout, None)) is not None:
                return active
        return None

    with ExitStack() as stack:
        active = [case for _ in range(batch_size) if (case := start_next(stack)) is not None]
        while active:
            choices = select_actions(policy, encoder, [case.request for case in active])
            next_batch = []
            for case, choice in zip(active, choices, strict=True):
                following = advance(case.index, case.rollout, choice) or start_next(stack)
                if following is not None:
                    next_batch.append(following)
            active = next_batch
    return tuple(completed[index] for index in range(len(cases)))


def evaluate(
    policy: PolicyInference,
    suite: BenchmarkSuite | None = None,
    *,
    batch_size: int | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> BenchmarkResult:
    """同一策略每次合批执行多个场景的决策，再按清单权重汇总 PPCD。"""
    batch_size = resolve_benchmark_batch_size(batch_size)
    suite = load_suite() if suite is None else suite
    job_tag = policy.data_spec.job_tag
    included = suite.categories_for_job(job_tag)
    if not any(category.weight > 0 for category in included):
        raise ValueError(f"benchmark suite has no scored category for {job_tag}")
    cases = tuple(case for category in included for case in category.cases)
    batch_size = min(batch_size, len(cases))
    if on_progress is not None:
        on_progress(0, len(cases))
    with InProcessEngine(job_tag, capacity=batch_size) as engine:
        results = iter(_score_cases(policy, engine, cases, batch_size, on_progress))
    categories = []
    for category in included:
        scored = tuple(islice(results, len(category.cases)))
        categories.append(CategoryResult(
            category.id, category.description, category.weight,
            fmean(case.ppcd for case in scored), scored,
        ))
    ppcd = fmean((category.ppcd for category in categories), (category.weight for category in categories))
    return BenchmarkResult(suite.version, job_tag, ppcd, tuple(categories))
