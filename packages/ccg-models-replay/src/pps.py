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
from ccg_runtime.engine.scheduler import (
    DECISION_TIME_EPSILON,
    DecisionScheduler,
)
from ccg_runtime.scene.state import SceneFactScheduler

from .context import LiveBatchBuilder, SceneTemplateProvider
from .parallel import ParallelRollouts, TrainingPolicyBackend
from .replay import replay_potency_per_second

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PpsResult:
    """一次木桩或副本回放的威力指标。"""

    output_gcds: int
    cumulative_potency: float
    cumulative_dot_potency: float
    duration_seconds: float
    pps: float


@torch.no_grad()
def evaluate_training_metrics(*, model, dataset, data_spec, vocab, config, device) -> dict[str, float]:
    """依次评估真实验证场景和空场景，分别保留两组 PPS。"""
    pps_config = config.pps
    if not pps_config.enabled:
        return {}

    if not math.isfinite(pps_config.normalization) or pps_config.normalization <= 0.0:
        raise ValueError("PPS normalization must be > 0")
    normalizer = _dataset_normalizer(dataset)
    schema = dataset.schema
    encoder = ContextEncoder(normalizer, schema, layout=dataset.state_layout).to(device)
    was_training = model.training
    policy_backend = TrainingPolicyBackend(model, device=device, precision=config.precision, context_encoder=encoder)
    cache_was_enabled = model._kv_cache_enabled

    def run(item, policy, engine):
        policy.configure_cache(pps_config.use_kv_cache)
        if item is None:
            provider = SceneTemplateProvider.empty(data_spec.scene_dim)
            end_time = pps_config.duration_seconds
            base_gcd = None
            label = "none"
        else:
            source_index, reader = item
            provider = SceneTemplateProvider.from_reader(reader)
            end_time = provider.facts.lookup.last_targetable_end()
            if end_time <= DECISION_TIME_EPSILON:
                raise ValueError(
                    "validation PPS source must have a positive replay window: "
                    f"fight={reader.fight_id!r} initial=0.0 end={end_time}"
                )
            base_gcd = reader.base_gcd
            label = f"{source_index}:{reader.fight_id}"
        with engine.create_backend(max_history=None, actual_base_gcd=base_gcd, fight_remaining=end_time) as backend:
            batcher = LiveBatchBuilder(
                backend=backend,
                vocab=vocab,
                normalizer=normalizer,
                schema=schema,
                skill_feature_names=dataset.skill_feature_names,
                scene_provider=provider,
                device=torch.device("cpu"),
                model_config=config.model,
                action_keys=data_spec.action_keys,
            )
            return _run_rollout(
                policy,
                backend,
                batcher,
                scene=provider.facts if item is not None else None,
                initial_time=0.0,
                end_time=end_time,
                expected_action_keys=data_spec.action_keys,
                source_label=label,
            )

    metrics = {}
    start = perf_counter()
    try:
        model.eval()
        with ParallelRollouts(policy_backend, job_tag=data_spec.job_tag) as rollouts:
            for scene in ("val", "none"):
                validation = scene == "val"
                label = "验证副本" if validation else "空场景"
                logger.info("PPS 开始回放%s", label)
                begin = perf_counter()
                sources = enumerate(dataset.iter_source_readers()) if validation else (None,)
                results = list(rollouts.map(run, sources))
                if not results:
                    raise ValueError("validation PPS found no source to replay")
                pps = sum(result.pps for result in results) / len(results)
                prefix = f"{scene}_pps"
                metrics[prefix] = pps
                metrics[f"{prefix}_normalized"] = pps / pps_config.normalization
                if validation:
                    metrics["val_pps_fights"] = float(len(results))
                metrics[f"{prefix}_output_gcds"] = float(sum(result.output_gcds for result in results))
                metrics[f"{prefix}_duration_seconds"] = sum(result.duration_seconds for result in results)
                metrics[f"{prefix}_cumulative_potency"] = sum(result.cumulative_potency for result in results)
                metrics[f"{prefix}_cumulative_dot_potency"] = sum(result.cumulative_dot_potency for result in results)
                end = perf_counter()
                logger.info("PPS 完成 %d 场%s，耗时 %.1f 秒，回放总耗时 %.1f 秒", len(results), label, end - begin, end - start)
    finally:
        policy_backend.configure_cache(cache_was_enabled)
        model.train(was_training)
    return metrics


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
    expected_action_keys,
    end_time: float,
    scene: SceneFactScheduler | None = None,
    initial_time: float = 0.0,
    source_label: str = "none",
) -> PpsResult:
    """木桩和副本都按模拟时间推进，GCD 数仅用于诊断。"""
    duration = end_time - initial_time
    if not math.isfinite(duration) or duration <= DECISION_TIME_EPSILON:
        raise ValueError(f"PPS requires a positive replay window for {source_label}")
    max_actions = max(1024, int(duration * 32.0))

    scheduler = DecisionScheduler(backend, scene)
    state = scheduler.observe_at(initial_time)
    initial_gcd = state.context["gcd_index"]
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
        selected_index = _select_legal_action(policy, batch, action_keys)
        action = None if selected_index is None else action_keys[selected_index]
        state = scheduler.step(state, action, end_time=end_time)

    cumulative_potency, cumulative_dot_potency, elapsed, pps = replay_potency_per_second(state, initial_time)
    if pps is None:
        raise RuntimeError(f"PPS rollout made no time progress for {source_label}")
    return PpsResult(
        output_gcds=state.context["gcd_index"] - initial_gcd,
        cumulative_potency=cumulative_potency,
        cumulative_dot_potency=cumulative_dot_potency,
        duration_seconds=elapsed,
        pps=pps,
    )


def _select_legal_action(policy, batch, action_keys) -> int | None:
    """没有合法动作时只推进模拟时钟，不占用模型推理批次。"""
    legal = batch["action_legal_mask"][0].bool()
    if not legal.any():
        return None
    logits = policy.raw_logits(batch, action_keys)[0]
    return int(logits.masked_fill(~legal, float("-inf")).argmax())
