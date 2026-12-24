"""单轮训练与验证：批次编码、损失、参数更新及指标采集。"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext

from ccg_contracts.repetition import RepetitionConfig
from ccg_contracts.training import ActionQualityLossConfig, ValuePreferenceConfig
from ccg_data.encoding.context_encoding import ContextEncoder
from ccg_kernels.losses.primary import primary_loss
from ccg_kernels.losses.value_preference import value_preference_totals
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.execution import autocast_context, move_batch
from ccg_kernels.sampling.logits import topk_hits
from ccg_models.repetition import prepare_repetition_penalty
from ccg_tensorboard.monitor import TensorBoardMonitor
from ccg_tensorboard.writer import write_scalar_metrics

from ..diagnostics import RuntimeDebugRecorder
from ..metrics import MetricAccumulator
from .loss import compose_training_loss, configured_auxiliary_losses
from .progress import EpochProgress

_DECISION_METRICS = ("cross_entropy_loss", "top1_accuracy", "top3_accuracy")


def _accuracy_counts(output, batch) -> dict[str, torch.Tensor]:
    counts = {}
    if "action_top1_counts" in output:
        counts["gcd_top1_accuracy"], counts["ogcd_top1_accuracy"] = output["action_top1_counts"].unbind()
    if "mtp_logits" in output:
        targets = batch["mtp_targets"]
        top1, top3 = topk_hits(output["mtp_logits"], targets)
        # 每一级独立跳过越过战斗或死亡边界的 -100，负标签不会命中任何动作。
        valid = targets.ne(-100)
        pairs = torch.stack((top1, valid, top3, valid), dim=-1).sum(dim=0).view(-1, 2, 2)
        for depth, (first, third) in enumerate(pairs.unbind(), start=1):
            counts[f"mtp_{depth}_top1_accuracy"] = first
            counts[f"mtp_{depth}_top3_accuracy"] = third
    return counts


def _decision_metrics(output, primary: torch.Tensor) -> dict[str, torch.Tensor]:
    return {
        "cross_entropy_loss": primary,
        "top1_accuracy": output["top1_accuracy"],
        "top3_accuracy": output["top3_accuracy"],
    }


def _debug_stage(recorder: RuntimeDebugRecorder | None, name: str):
    """在关闭调试时返回零开销的空上下文。"""
    if recorder is None:
        return nullcontext()
    return recorder.stage(name)


def train_epoch(
    model,
    loader,
    optimizer,
    scheduler,
    device,
    precision: str = "float32",
    *,
    action_quality: ActionQualityLossConfig | None = None,
    value_preference: ValuePreferenceConfig | None = None,
    mtp_schedule: Callable[[int], float] | None = None,
    runtime_debug: RuntimeDebugRecorder | None = None,
    epoch: int = 0,
    max_epochs: int | None = None,
    tensorboard_writer=None,
    tensorboard_monitor: TensorBoardMonitor | None = None,
    tensorboard_log_every_steps: int = 50,
    global_step_offset: int = 0,
    context_encoder: ContextEncoder | None = None,
) -> dict[str, float]:
    model.train()
    auxiliary_losses = configured_auxiliary_losses(value_preference=value_preference)
    mtp_metrics = ("mtp_loss", "mtp_weight") if mtp_schedule is not None else ()
    totals = MetricAccumulator(
        ("loss", *_DECISION_METRICS, *(term.metric_name for term in auxiliary_losses), *mtp_metrics),
        device=device,
    )
    if tensorboard_writer is not None and tensorboard_log_every_steps < 1:
        raise ValueError("tensorboard_log_every_steps must be >= 1")
    interval_totals = (
        MetricAccumulator((*totals.names, "learning_rate", "gradient_norm"), device=device)
        if tensorboard_writer is not None
        else None
    )
    repetition = getattr(model, "repetition", RepetitionConfig())
    with EpochProgress(
        totals, device, epoch=epoch, max_epochs=max_epochs, phase="Epoch", total=len(loader),
    ) as progress:
        for step, batch in enumerate(loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            if runtime_debug is not None:
                runtime_debug.begin_step(epoch=epoch, step=step, batch=batch)
            try:
                with _debug_stage(runtime_debug, "batch_to_device"):
                    batch = prepare_repetition_penalty(batch, repetition)
                    batch = move_batch(batch, device, non_blocking=device.type == "cuda")
                if context_encoder is not None:
                    with _debug_stage(runtime_debug, "context_encoding"):
                        batch = context_encoder.encode(batch)
                if tensorboard_monitor is not None:
                    with autocast_context(device, precision):
                        tensorboard_monitor.log_graph(batch)
                with _debug_stage(runtime_debug, "forward"), autocast_context(device, precision):
                    output = model(batch)
                with _debug_stage(runtime_debug, "training_loss"):
                    mtp_weight = mtp_schedule(scheduler.last_epoch) if mtp_schedule is not None else None
                    losses = compose_training_loss(
                        output,
                        batch,
                        auxiliary_losses,
                        action_quality=action_quality,
                        mtp_weight=mtp_weight,
                    )
                with _debug_stage(runtime_debug, "backward"):
                    losses.total.backward()
                with _debug_stage(runtime_debug, "clip_grad_norm"):
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                global_step = global_step_offset + step
                if tensorboard_monitor is not None:
                    tensorboard_monitor.log_gradients(global_step, grad_norm=grad_norm)
                # 记录这次更新真正使用的学习率，调度器推进后的值属于下一次更新。
                learning_rate = optimizer.param_groups[0]["lr"]
                with _debug_stage(runtime_debug, "optimizer_step"):
                    optimizer.step()
                with _debug_stage(runtime_debug, "scheduler_step"):
                    scheduler.step()
            finally:
                if runtime_debug is not None:
                    runtime_debug.end_step()
            count = batch["label_index"].shape[0]
            step_metrics = {"loss": losses.total, **_decision_metrics(output, losses.primary), **losses.auxiliary}
            counts = _accuracy_counts(output, batch)
            if mtp_weight is not None:
                step_metrics["mtp_weight"] = torch.full((), mtp_weight, dtype=torch.float64, device=device)
            totals.update(step_metrics, weight=count, counts=counts)
            if interval_totals is not None:
                interval_totals.update(
                    {
                        **step_metrics,
                        "learning_rate": torch.full((), learning_rate, dtype=torch.float64, device=device),
                        "gradient_norm": torch.as_tensor(grad_norm, device=device),
                    },
                    weight=count,
                    counts=counts,
                )
            if tensorboard_monitor is not None:
                tensorboard_monitor.log_step(
                    output["logits"], global_step=global_step, labels=batch["label_index"],
                )
            if tensorboard_writer is not None and (
                step % tensorboard_log_every_steps == 0 or step == len(loader)
            ):
                write_scalar_metrics(
                    tensorboard_writer,
                    interval_totals.mean(),
                    prefix="train/step",
                    global_step=global_step_offset + step,
                )
                # 每个点汇总本日志区间的所有样本，末尾不足一个区间也会写入。
                interval_totals = MetricAccumulator(interval_totals.names, device=device)
            progress.update()
    return totals.mean()


class _ValidationMetrics(MetricAccumulator):
    """主策略按决策、价值偏好按有效动作对归一化，汇报时再组合损失。"""

    def __init__(self, device, value_weight: float):
        super().__init__(_DECISION_METRICS, device=device)
        self.display_names = ("loss", *self.names, "value_preference_loss")
        self.value_weight = value_weight

    def mean(self) -> dict[str, float]:
        metrics = super().mean()
        value = metrics.setdefault("value_preference_loss", 0.0)
        metrics["loss"] = metrics["cross_entropy_loss"] + self.value_weight * value
        return metrics


@torch.no_grad()
def validate(
    model,
    loader,
    device,
    precision: str = "float32",
    *,
    value_preference: ValuePreferenceConfig | None = None,
    epoch: int = 0,
    max_epochs: int | None = None,
    context_encoder: ContextEncoder | None = None,
    tensorboard_monitor: TensorBoardMonitor | None = None,
    global_step: int = 0,
) -> dict[str, float]:
    model.eval()
    value_preference = value_preference or ValuePreferenceConfig()
    totals = _ValidationMetrics(device, value_preference.loss_weight if value_preference.enabled else 0.0)
    repetition = getattr(model, "repetition", RepetitionConfig())
    if tensorboard_monitor is not None:
        tensorboard_monitor.begin_validation()
    with EpochProgress(
        totals, device, epoch=epoch, max_epochs=max_epochs, phase="Val", total=len(loader),
    ) as progress:
        for batch in loader:
            batch = prepare_repetition_penalty(batch, repetition)
            batch = move_batch(batch, device, non_blocking=device.type == "cuda")
            if context_encoder is not None:
                batch = context_encoder.encode(batch)
            with autocast_context(device, precision):
                output = model(batch)
            if tensorboard_monitor is not None:
                tensorboard_monitor.update_validation(output["logits"], batch["label_index"])
            counts = _accuracy_counts(output, batch)
            if totals.value_weight > 0:
                counts["value_preference_loss"] = torch.stack(
                    value_preference_totals(output["logits"], batch, value_preference)
                )
            totals.update(
                _decision_metrics(output, primary_loss(output, batch)),
                weight=batch["label_index"].shape[0],
                counts=counts,
            )
            progress.update()
    if tensorboard_monitor is not None:
        tensorboard_monitor.end_validation(global_step=global_step)
    return totals.mean()
