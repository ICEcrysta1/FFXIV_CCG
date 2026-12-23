"""GRPO 优势、策略损失与磁盘轨迹的流式参数更新。"""

from __future__ import annotations

from collections.abc import Sequence

from ccg_kernels.losses.grpo import clipped_policy_loss
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.execution import autocast_context, move_batch
from ccg_models_replay.parallel import collate_live_batches

from common.policy.model.repetition import (
    apply_repetition_penalty,
    prepare_repetition_penalty,
)
from common.training.metrics import MetricAccumulator
from common.training.tensorboard import write_scalar_metrics
from common.training.tensorboard_monitor import TensorBoardMonitor

from .config import GrpoConfig
from .storage import GrpoDecision, GrpoRolloutStore


def collate_grpo_decisions(
    decisions: Sequence[GrpoDecision],
) -> dict[str, object]:
    return collate_live_batches([decision.batch for decision in decisions])


def compute_grpo_loss(
    model,
    batch: dict[str, object],
    *,
    action_indices: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    grpo: GrpoConfig,
    repetition,
    device: torch.device,
    precision: str,
    diagnostics: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """计算 token-level clipped GRPO loss，指标保留为脱离计算图的设备 tensor。"""
    with autocast_context(device, precision):
        model_logits = model(batch)["logits"]
    logits = apply_repetition_penalty(model_logits, batch, repetition).float()
    if diagnostics is not None:
        diagnostics["model_logits"] = model_logits.detach()
    return clipped_policy_loss(
        logits, batch["action_legal_mask"].bool(),
        action_indices=action_indices, old_logprobs=old_logprobs, advantages=advantages,
        temperature=grpo.temperature, top_p=grpo.top_p,
        clip_low=grpo.clip_low, clip_high=grpo.clip_high, kl_coefficient=grpo.kl_coefficient,
        diagnostics=diagnostics,
    )


def _update_policy(
    model,
    optimizer,
    scheduler,
    store: GrpoRolloutStore,
    *,
    grpo: GrpoConfig,
    repetition,
    device: torch.device,
    precision: str,
    tensorboard_writer=None,
    tensorboard_monitor: TensorBoardMonitor | None = None,
    tensorboard_log_every_steps: int = 50,
    global_step_offset: int = 0,
) -> dict[str, float]:
    """从磁盘轨迹逐批读取决策并执行 GRPO 的 inner updates。"""
    if store.total_decisions < 1:
        raise ValueError("GRPO rollout produced no trainable decisions")

    totals = MetricAccumulator(
        ("loss", "policy_loss", "kl", "entropy", "clip_fraction", "mean_ratio"),
        device=device,
    )
    update_count = 0
    interval_metrics = (
        MetricAccumulator((*totals.names, "grad_norm"), device=device)
        if tensorboard_writer is not None else None
    )
    interval_learning_rate_total = 0.0

    def flush_interval(global_step: int) -> None:
        nonlocal interval_metrics, interval_learning_rate_total
        if interval_metrics is None or interval_metrics.weight == 0:
            return
        write_scalar_metrics(
            tensorboard_writer,
            {
                **interval_metrics.mean(),
                "learning_rate": interval_learning_rate_total / interval_metrics.weight,
                "next_learning_rate": optimizer.param_groups[0]["lr"],
            },
            prefix="grpo/update",
            global_step=global_step,
        )
        interval_metrics = MetricAccumulator((*totals.names, "grad_norm"), device=device)
        interval_learning_rate_total = 0.0

    # rollout 行为策略和训练前向必须使用同一确定性分布；GRPO 不需要
    # BC 阶段的 dropout 噪声，否则零优势组会被 KL 项的随机 dropout 误更新。
    model.eval()
    def update_minibatch(
        selected_decisions: list[GrpoDecision],
        minibatch_advantages: torch.Tensor,
    ) -> None:
        nonlocal update_count, interval_learning_rate_total
        global_step = global_step_offset + update_count + 1
        batch = move_batch(
            prepare_repetition_penalty(
                collate_grpo_decisions(selected_decisions), repetition,
            ),
            device,
            non_blocking=device.type == "cuda",
        )
        action_indices = torch.tensor(
            [decision.action_index for decision in selected_decisions],
            dtype=torch.long,
            device=device,
        )
        old_logprobs = torch.tensor(
            [decision.old_logprob for decision in selected_decisions],
            dtype=torch.float32,
            device=device,
        )
        minibatch_advantages = minibatch_advantages.to(device=device)
        diagnostics = (
            {} if tensorboard_monitor is not None
            and tensorboard_monitor.should_log_histograms(global_step) else None
        )
        if tensorboard_monitor is not None:
            tensorboard_monitor.log_graph(batch)
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = compute_grpo_loss(
            model,
            batch,
            action_indices=action_indices,
            old_logprobs=old_logprobs,
            advantages=minibatch_advantages,
            grpo=grpo,
            repetition=repetition,
            device=device,
            precision=precision,
            **({"diagnostics": diagnostics} if diagnostics is not None else {}),
        )
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        if tensorboard_monitor is not None:
            tensorboard_monitor.log_gradients(global_step, grad_norm=grad_norm)
        if diagnostics is not None and tensorboard_monitor is not None:
            model_logits = diagnostics.pop("model_logits", None)
            if model_logits is not None:
                tensorboard_monitor.log_step(
                    model_logits, global_step=global_step, prefix="grpo/model",
                )
            tensorboard_monitor.log_distributions(
                diagnostics, global_step=global_step, prefix="grpo/update",
            )
        # 当前更新使用的是 scheduler 推进之前的学习率。
        learning_rate = float(optimizer.param_groups[0]["lr"])
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        minibatch_size = len(selected_decisions)
        totals.update(metrics, weight=minibatch_size)
        if interval_metrics is not None:
            interval_metrics.update({**metrics, "grad_norm": grad_norm}, weight=minibatch_size)
            interval_learning_rate_total += learning_rate * minibatch_size
        update_count += 1
        if global_step == 1 or global_step % tensorboard_log_every_steps == 0:
            flush_interval(global_step)

    for _ in range(grpo.inner_updates):
        for selected_decisions, minibatch_advantages in store.iter_minibatches(grpo.minibatch_size):
            update_minibatch(selected_decisions, minibatch_advantages)
    flush_interval(global_step_offset + update_count)
    return totals.mean() | {"optimizer_updates": float(update_count)}


def _weighted_advantage_mean(
    store: GrpoRolloutStore,
    advantages: Sequence[float],
) -> float:
    """按决策数量计算与旧内存实现一致的 advantage 均值。"""
    if len(advantages) != len(store.entries) or store.total_decisions < 1:
        raise ValueError("GRPO advantage summary is not aligned with rollout store")
    weighted_total = sum(
        float(advantage) * entry.decision_count
        for entry, advantage in zip(store.entries, advantages, strict=True)
    )
    return weighted_total / store.total_decisions


def _weighted_advantage_std(
    store: GrpoRolloutStore,
    advantages: Sequence[float],
) -> float:
    """按决策数量计算磁盘流式 rollout 的 advantage 标准差。"""
    mean = _weighted_advantage_mean(store, advantages)
    weighted_squared = sum(
        (float(advantage) - mean) ** 2 * entry.decision_count
        for entry, advantage in zip(store.entries, advantages, strict=True)
    )
    return (weighted_squared / store.total_decisions) ** 0.5
