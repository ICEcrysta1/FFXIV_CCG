"""训练期间的模型自回归 PPS 评估（Rust 状态机后端版）。"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from time import perf_counter

from ccg_data.encoding.context_encoding import ContextEncoder
from ccg_data.encoding.normalizer import Normalizer
from ccg_kernels.pytorch.backend import torch
from ccg_runtime.engine.backend import InProcessBackend
from ccg_runtime.scene.state import SceneFactScheduler

from .context import LiveBatchBuilder, SceneTemplateProvider
from .parallel import ParallelRollouts, TrainingPolicyBackend
from .replay import replay_potency_per_second
from .scheduler import (
    DECISION_TIME_EPSILON,
    OGCD_WAIT_ACTION_KEY,
    DecisionScheduler,
    is_gcd_decision,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PpsResult:
    """一次木桩或副本回放的威力指标。"""

    output_gcds: int
    cumulative_potency: float
    cumulative_dot_potency: float
    duration_seconds: float
    pps: float
    normalized_pps: float


def evaluate_training_metrics(*, model, dataset, data_spec, vocab, config, device) -> dict[str, float]:
    """依次评估真实验证场景和空场景，分别保留两组 PPS。"""
    if not config.pps.enabled:
        return {}
    inputs = {
        "model": model, "dataset": dataset, "data_spec": data_spec,
        "vocab": vocab, "config": config, "device": device,
    }
    start = perf_counter()
    logger.info("PPS 开始回放验证副本")
    validation = evaluate_validation_pps(**inputs)
    split = perf_counter()
    logger.info("PPS 完成 %d 场副本，耗时 %.1f 秒，开始回放空场景", validation["val_pps_fights"], split - start)
    empty = evaluate_none_pps(**inputs)
    end = perf_counter()
    logger.info("PPS 空场景耗时 %.1f 秒，回放总耗时 %.1f 秒", end - split, end - start)
    return {**validation, **empty}


def evaluate_none_pps(
    model,
    *,
    dataset,
    data_spec,
    vocab,
    config,
    device: torch.device,
) -> dict[str, float]:
    """从空历史初始状态开始，执行模型 Top-1 合法动作并计算 none_pps。"""
    pps_config = config.pps
    if not pps_config.enabled:
        return {}

    normalizer = _dataset_normalizer(dataset)
    model.eval()
    policy_backend = _training_policy(model, device, config, normalizer, dataset.schema, data_spec)
    cache_was_enabled = model._kv_cache_enabled

    def run_empty(_item, policy, engine):
        policy.configure_cache(cache_was_enabled)
        with engine.create_backend(max_history=None, fight_remaining=pps_config.duration_seconds) as backend:
            batcher = LiveBatchBuilder(
                backend=backend,
                vocab=vocab,
                normalizer=normalizer,
                schema=dataset.schema,
                skill_feature_names=dataset.skill_feature_names,
                scene_provider=SceneTemplateProvider.empty(data_spec.scene_dim),
                device=torch.device("cpu"),
                model_config=config.model,
                action_keys=data_spec.action_keys,
                action_is_gcd=data_spec.action_is_gcd,
            )
            return _run_rollout(
                policy,
                backend,
                batcher,
                end_time=pps_config.duration_seconds,
                normalization=pps_config.normalization,
                expected_action_keys=data_spec.action_keys,
            )

    try:
        with ParallelRollouts(policy_backend, job_tag=data_spec.job_tag, workers=1) as rollouts:
            result, = rollouts.map(run_empty, (None,))
    finally:
        policy_backend.configure_cache(cache_was_enabled)
    return {
        "none_pps": result.pps,
        "none_pps_normalized": result.normalized_pps,
        "none_pps_output_gcds": float(result.output_gcds),
        "none_pps_duration_seconds": result.duration_seconds,
        "none_pps_cumulative_potency": result.cumulative_potency,
        "none_pps_cumulative_dot_potency": result.cumulative_dot_potency,
    }


@torch.no_grad()
def evaluate_validation_pps(
    model,
    *,
    dataset,
    data_spec,
    vocab,
    config,
    device: torch.device,
) -> dict[str, float]:
    """按验证副本执行模型自回归回放，并平均每个副本的最终 PPS。"""
    pps_config = config.pps
    if not pps_config.enabled:
        return {}

    normalizer = _dataset_normalizer(dataset)
    model.eval()
    cache_was_enabled = model._kv_cache_enabled
    policy_backend = _training_policy(model, device, config, normalizer, dataset.schema, data_spec)

    def run_source(item, policy, engine):
        source_index, reader = item
        policy.configure_cache(pps_config.use_kv_cache)
        initial_time = float(reader.step_metadata(0)["time_offset"])
        scene_provider = SceneTemplateProvider.from_reader(reader)
        fight_end_time = scene_provider.facts.lookup.last_targetable_end()
        if fight_end_time <= initial_time + DECISION_TIME_EPSILON:
            raise ValueError(
                "validation PPS source must have a positive replay window: "
                f"fight={reader.fight_id!r} initial={initial_time} end={fight_end_time}"
            )
        with engine.create_backend(
            max_history=None,
            actual_base_gcd=_infer_initial_base_gcd(reader, job_tag=data_spec.job_tag),
            fight_remaining=fight_end_time - initial_time,
            initial_timestamp=initial_time,
        ) as backend:
            batcher = LiveBatchBuilder(
                backend=backend,
                vocab=vocab,
                normalizer=normalizer,
                schema=dataset.schema,
                skill_feature_names=dataset.skill_feature_names,
                scene_provider=scene_provider,
                device=torch.device("cpu"),
                model_config=config.model,
                action_keys=data_spec.action_keys,
                action_is_gcd=data_spec.action_is_gcd,
            )
            return _run_rollout(
                policy,
                backend,
                batcher,
                scene=scene_provider.facts,
                initial_time=initial_time,
                end_time=fight_end_time,
                normalization=pps_config.normalization,
                expected_action_keys=data_spec.action_keys,
                source_label=f"{source_index}:{reader.fight_id}",
            )

    try:
        with ParallelRollouts(policy_backend, job_tag=data_spec.job_tag) as rollouts:
            source_results = list(rollouts.map(run_source, enumerate(dataset.iter_source_readers())))
    finally:
        policy_backend.configure_cache(cache_was_enabled)

    if not source_results:
        raise ValueError("validation PPS found no source to replay")

    average_pps = sum(result.pps for result in source_results) / len(source_results)
    return {
        "val_pps": average_pps,
        "val_pps_normalized": average_pps / pps_config.normalization,
        "val_pps_fights": float(len(source_results)),
        "val_pps_output_gcds": float(sum(result.output_gcds for result in source_results)),
        "val_pps_duration_seconds": sum(result.duration_seconds for result in source_results),
        "val_pps_cumulative_potency": sum(
            result.cumulative_potency for result in source_results
        ),
        "val_pps_cumulative_dot_potency": sum(
            result.cumulative_dot_potency for result in source_results
        ),
    }


def _infer_initial_base_gcd(reader, *, job_tag: str) -> float:
    """从缓存的原始绝对请求状态读取基础 GCD，不从模型差分反推。"""
    sample = reader.sample(0)
    vector = sample.get("current_state_abs_values")
    null_mask = sample.get("current_state_null_mask")
    if vector is None or null_mask is None:
        raise ValueError("validation PPS cache is missing initial current state")
    schema = reader.schema
    layout = schema.state_layout(reader.action_keys)
    if tuple(vector.shape) != (layout.base_state_dim,):
        raise ValueError("validation PPS current state width differs from schema")
    slices = layout.group_slices
    groups = {group.group_key: group.feature_keys for group in layout.base_groups}

    def initial_value(group: str, feature: str) -> float:
        keys = groups[group]
        try:
            index = slices[group].start + keys.index(feature)
        except ValueError as exc:
            raise ValueError(f"validation PPS initial state is missing {feature}") from exc
        if bool(null_mask[index]):
            raise ValueError(f"validation PPS initial state has null {feature}")
        return float(vector[index])

    base_gcd = initial_value("player_state", "request_state.current_gcd_seconds")
    if job_tag == "black_mage":
        status_feature = "request_state.job.ley_lines.active"
        if status_feature not in groups.get("buff_state", ()):
            raise ValueError("validation PPS initial state is missing Ley Lines status")
        if initial_value("buff_state", status_feature) >= 0.5:
            from ccg_contracts.game import load_project_config

            multiplier = float(load_project_config(job_tag=job_tag).job.timing["ley_lines_haste_multiplier"])
            if not math.isfinite(multiplier) or multiplier <= 0.0:
                raise ValueError("invalid Ley Lines haste multiplier")
            base_gcd /= multiplier
    if not math.isfinite(base_gcd) or base_gcd <= DECISION_TIME_EPSILON:
        raise ValueError(f"invalid initial base GCD recovered from cache: {base_gcd!r}")
    return base_gcd


def _training_policy(model, device, config, normalizer, schema, data_spec):
    encoder = ContextEncoder(normalizer, schema, layout=schema.state_layout(data_spec.action_keys)).to(device)
    return TrainingPolicyBackend(model, device=device, precision=config.precision, context_encoder=encoder)


def _dataset_normalizer(dataset) -> Normalizer:
    """复用训练/cache权威契约，禁止重新按本机默认值建立归一化器。"""
    saved = dataset.normalizer
    if saved is None:
        raise ValueError("PPS dataset must expose its saved normalizer")
    restored = Normalizer.from_contract(saved.normalization_contract)
    restored.register_schema(dataset.schema)
    return restored


def _run_rollout(
    policy,
    backend: InProcessBackend,
    batcher,
    *,
    normalization: float,
    expected_action_keys,
    end_time: float,
    scene: SceneFactScheduler | None = None,
    initial_time: float = 0.0,
    source_label: str = "none",
) -> PpsResult:
    """木桩和副本都按模拟时间推进，GCD 数仅用于诊断。"""
    if not math.isfinite(normalization) or normalization <= 0.0:
        raise ValueError("PPS normalization must be > 0")
    duration = end_time - initial_time
    if not math.isfinite(duration) or duration <= DECISION_TIME_EPSILON:
        raise ValueError(f"PPS requires a positive replay window for {source_label}")
    max_actions = max(1024, int(duration * 32.0))

    scheduler = DecisionScheduler(backend, scene)
    state = scheduler.observe_at(initial_time)
    output_gcds = 0
    action_count = 0
    expected_action_keys = tuple(expected_action_keys)

    while state.timestamp < end_time - DECISION_TIME_EPSILON:
        action_count += 1
        if action_count > max_actions:
            raise RuntimeError(f"PPS rollout exceeded its action safety limit for {source_label}: {max_actions}")

        batch, action_keys = batcher.build_raw(state)
        if tuple(action_keys) != expected_action_keys:
            raise ValueError(
                "PPS action order mismatch: "
                f"live={action_keys!r} cache={expected_action_keys!r}"
            )
        logits = policy.raw_logits(batch, action_keys)[0]
        legal_mask = batch["action_legal_mask"][0].bool()
        selected_index, has_legal_action = _select_legal_action(logits, legal_mask)
        if not has_legal_action:
            advanced = scheduler.advance_to_next_decision(state, end_time=end_time)
            if advanced is None:
                raise RuntimeError("PPS live state has no legal action")
            state = advanced
            continue
        action_key = action_keys[selected_index]
        if action_key == OGCD_WAIT_ACTION_KEY:
            state = scheduler.advance_wait(state, end_time=end_time)
            continue
        action_kind = "gcd" if is_gcd_decision(state.context["gcd_remaining_seconds"]) else "ogcd"
        previous_gcd_index = state.context["gcd_index"]
        submission = backend.submit_action(state.timestamp, action_key)
        if not submission.accepted:
            raise RuntimeError(f"PPS action rejected: {action_key} ({submission.reason})")
        state = scheduler.advance_submitted_action(state, submission, action_kind=action_kind, end_time=end_time)
        if state.context["gcd_index"] > previous_gcd_index:
            output_gcds += 1

    cumulative_potency, cumulative_dot_potency, elapsed, pps = replay_potency_per_second(state, initial_time)
    if pps is None:
        raise RuntimeError(f"PPS rollout made no time progress for {source_label}")
    return PpsResult(
        output_gcds=output_gcds,
        cumulative_potency=cumulative_potency,
        cumulative_dot_potency=cumulative_dot_potency,
        duration_seconds=elapsed,
        pps=pps,
        normalized_pps=pps / normalization,
    )


def _select_legal_action(
    logits: torch.Tensor,
    legal_mask: torch.Tensor,
) -> tuple[int, bool]:
    """整批分数已回到 CPU，每条轨迹按自己的合法动作选 Top-1。"""
    selected_index = logits.masked_fill(~legal_mask, float("-inf")).argmax()
    return int(selected_index), bool(legal_mask.any())
