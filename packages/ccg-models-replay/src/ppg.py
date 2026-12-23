"""训练期间的模型自回归 PPG 评估（Rust 状态机后端版）。"""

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
from .replay import read_replay_cumulative_potency
from .scheduler import (
    DECISION_TIME_EPSILON,
    OGCD_WAIT_ACTION_KEY,
    DecisionScheduler,
    is_gcd_decision,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PpgResult:
    """一次木桩或副本回放的威力指标。"""

    output_gcds: int
    cumulative_potency: float
    cumulative_dot_potency: float
    ppg: float
    normalized_ppg: float


def evaluate_training_metrics(*, model, dataset, data_spec, vocab, config, device) -> dict[str, float]:
    """依次评估真实验证场景和空场景，分别保留两组 PPG。"""
    if not config.ppg.enabled:
        return {}
    inputs = {
        "model": model, "dataset": dataset, "data_spec": data_spec,
        "vocab": vocab, "config": config, "device": device,
    }
    start = perf_counter()
    logger.info("PPG 开始回放验证副本")
    validation = evaluate_validation_ppg(**inputs)
    split = perf_counter()
    logger.info("PPG 完成 %d 场副本，耗时 %.1f 秒，开始回放空场景", validation["val_ppg_fights"], split - start)
    empty = evaluate_none_ppg(**inputs)
    end = perf_counter()
    logger.info("PPG 空场景耗时 %.1f 秒，回放总耗时 %.1f 秒", end - split, end - start)
    return {**validation, **empty}


def evaluate_none_ppg(
    model,
    *,
    dataset,
    data_spec,
    vocab,
    config,
    device: torch.device,
) -> dict[str, float]:
    """从空历史初始状态开始，执行模型 Top-1 合法动作并计算 none_ppg。"""
    ppg_config = config.ppg
    if not ppg_config.enabled:
        return {}

    normalizer = _dataset_normalizer(dataset)
    model.eval()
    policy_backend = _training_policy(model, device, config, normalizer, dataset.schema, data_spec)
    cache_was_enabled = model._kv_cache_enabled

    def run_empty(_item, policy, engine):
        policy.configure_cache(cache_was_enabled)
        with engine.create_backend(max_history=None) as backend:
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
                gcd_count=ppg_config.gcd_count,
                normalization=ppg_config.normalization,
                expected_action_keys=data_spec.action_keys,
            )

    try:
        with ParallelRollouts(policy_backend, job_tag=data_spec.job_tag, workers=1) as rollouts:
            result, = rollouts.map(run_empty, (None,))
    finally:
        policy_backend.configure_cache(cache_was_enabled)
    return {
        "none_ppg": result.ppg,
        "none_ppg_normalized": result.normalized_ppg,
        "none_ppg_output_gcds": float(result.output_gcds),
        "none_ppg_cumulative_potency": result.cumulative_potency,
        "none_ppg_cumulative_dot_potency": result.cumulative_dot_potency,
    }


@torch.no_grad()
def evaluate_validation_ppg(
    model,
    *,
    dataset,
    data_spec,
    vocab,
    config,
    device: torch.device,
) -> dict[str, float]:
    """按验证副本执行模型自回归回放，并平均每个副本的最终 PPG。"""
    ppg_config = config.ppg
    if not ppg_config.enabled:
        return {}

    normalizer = _dataset_normalizer(dataset)
    model.eval()
    cache_was_enabled = model._kv_cache_enabled
    policy_backend = _training_policy(model, device, config, normalizer, dataset.schema, data_spec)

    def run_source(item, policy, engine):
        source_index, reader = item
        policy.configure_cache(ppg_config.use_kv_cache)
        initial_time = float(reader.step_metadata(0)["time_offset"])
        scene_provider = SceneTemplateProvider.from_reader(reader)
        fight_end_time = scene_provider.facts.lookup.last_targetable_end()
        if fight_end_time <= initial_time + DECISION_TIME_EPSILON:
            raise ValueError(
                "validation PPG source must have a positive replay window: "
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
                normalization=ppg_config.normalization,
                expected_action_keys=data_spec.action_keys,
                source_label=f"{source_index}:{reader.fight_id}",
            )

    try:
        with ParallelRollouts(policy_backend, job_tag=data_spec.job_tag) as rollouts:
            source_results = list(rollouts.map(run_source, enumerate(dataset.iter_source_readers())))
    finally:
        policy_backend.configure_cache(cache_was_enabled)

    if not source_results:
        raise ValueError("validation PPG found no source to replay")

    average_ppg = sum(result.ppg for result in source_results) / len(source_results)
    return {
        "val_ppg": average_ppg,
        "val_ppg_normalized": average_ppg / ppg_config.normalization,
        "val_ppg_fights": float(len(source_results)),
        "val_ppg_output_gcds": float(sum(result.output_gcds for result in source_results)),
        "val_ppg_cumulative_potency": sum(
            result.cumulative_potency for result in source_results
        ),
        "val_ppg_cumulative_dot_potency": sum(
            result.cumulative_dot_potency for result in source_results
        ),
    }


def _infer_initial_base_gcd(reader, *, job_tag: str) -> float:
    """从缓存的原始绝对请求状态读取基础 GCD，不从模型差分反推。"""
    sample = reader.sample(0)
    vector = sample.get("current_state_abs_values")
    null_mask = sample.get("current_state_null_mask")
    if vector is None or null_mask is None:
        raise ValueError("validation PPG cache is missing initial current state")
    schema = reader.schema
    layout = schema.state_layout(reader.action_keys)
    if tuple(vector.shape) != (layout.base_state_dim,):
        raise ValueError("validation PPG current state width differs from schema")
    slices = layout.group_slices
    groups = {group.group_key: group.feature_keys for group in layout.base_groups}

    def initial_value(group: str, feature: str) -> float:
        keys = groups[group]
        try:
            index = slices[group].start + keys.index(feature)
        except ValueError as exc:
            raise ValueError(f"validation PPG initial state is missing {feature}") from exc
        if bool(null_mask[index]):
            raise ValueError(f"validation PPG initial state has null {feature}")
        return float(vector[index])

    base_gcd = initial_value("player_state", "request_state.current_gcd_seconds")
    if job_tag == "black_mage":
        status_feature = "request_state.job.ley_lines.active"
        if status_feature not in groups.get("buff_state", ()):
            raise ValueError("validation PPG initial state is missing Ley Lines status")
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
        raise ValueError("PPG dataset must expose its saved normalizer")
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
    gcd_count: int | None = None,
    scene: SceneFactScheduler | None = None,
    initial_time: float = 0.0,
    end_time: float | None = None,
    source_label: str = "",
) -> PpgResult:
    """木桩按输出 GCD 数、验证副本按战斗结束时刻终止。"""
    if normalization <= 0.0:
        raise ValueError("PPG normalization must be > 0")
    if end_time is None:
        if gcd_count is None or gcd_count < 1:
            raise ValueError("PPG gcd_count must be >= 1")
        max_actions = max(gcd_count * 16, gcd_count + 32)
        limit_error = (
            "PPG autoregressive rollout exceeded its action safety limit "
            f"before reaching {gcd_count} GCDs"
        )
    else:
        max_actions = max(1024, int((end_time - initial_time) * 32.0))
        limit_error = (
            "validation PPG autoregressive rollout exceeded its action safety limit "
            f"for {source_label}: {max_actions}"
        )

    scheduler = DecisionScheduler(backend, scene)
    state = scheduler.observe_at(initial_time)
    output_gcds = 0
    action_count = 0
    expected_action_keys = tuple(expected_action_keys)

    while True:
        if end_time is not None and state.timestamp >= end_time - DECISION_TIME_EPSILON:
            break
        if gcd_count is not None and output_gcds >= gcd_count:
            break
        action_count += 1
        if action_count > max_actions:
            raise RuntimeError(limit_error)

        batch, action_keys = batcher.build_raw(state)
        if tuple(action_keys) != expected_action_keys:
            raise ValueError(
                "PPG action order mismatch: "
                f"live={action_keys!r} cache={expected_action_keys!r}"
            )
        logits = policy.raw_logits(batch, action_keys)[0]
        legal_mask = batch["action_legal_mask"][0].bool()
        selected_index, has_legal_action = _select_legal_action(logits, legal_mask)
        if not has_legal_action:
            advanced = scheduler.advance_to_next_decision(state, end_time=end_time)
            if advanced is not None:
                state = advanced
                continue
            if end_time is None:
                raise RuntimeError("PPG live state has no legal action")
            logger.warning(
                "验证 PPG 副本动作全非法，跳过本副本并记 PPG=0: "
                "source=%s time=%.4f executed_gcds=%d",
                source_label,
                state.timestamp,
                output_gcds,
            )
            return PpgResult(
                output_gcds=0,
                cumulative_potency=0.0,
                cumulative_dot_potency=0.0,
                ppg=0.0,
                normalized_ppg=0.0,
            )
        action_key = action_keys[selected_index]
        if action_key == OGCD_WAIT_ACTION_KEY:
            state = scheduler.advance_wait(state, end_time=end_time)
            continue
        action_kind = "gcd" if is_gcd_decision(state.context["gcd_remaining_seconds"]) else "ogcd"
        previous_gcd_index = state.context["gcd_index"]
        submission = backend.submit_action(state.timestamp, action_key)
        if not submission.accepted:
            label = "validation PPG" if end_time is not None else "PPG"
            raise RuntimeError(f"{label} action rejected: {action_key} ({submission.reason})")
        state = scheduler.advance_submitted_action(state, submission, action_kind=action_kind, end_time=end_time)
        if state.context["gcd_index"] > previous_gcd_index:
            output_gcds += 1

    cumulative_potency, cumulative_dot_potency = read_replay_cumulative_potency(state)
    total_potency = cumulative_potency + cumulative_dot_potency
    if output_gcds < 1:
        raise RuntimeError(
            "validation PPG rollout reached its end without executing a GCD "
            f"for {source_label}"
        )
    ppg = total_potency / float(output_gcds)
    return PpgResult(
        output_gcds=output_gcds,
        cumulative_potency=cumulative_potency,
        cumulative_dot_potency=cumulative_dot_potency,
        ppg=ppg,
        normalized_ppg=ppg / normalization,
    )


def _select_legal_action(
    logits: torch.Tensor,
    legal_mask: torch.Tensor,
) -> tuple[int, bool]:
    """整批分数已回到 CPU，每条轨迹按自己的合法动作选 Top-1。"""
    selected_index = logits.masked_fill(~legal_mask, float("-inf")).argmax()
    return int(selected_index), bool(legal_mask.any())
