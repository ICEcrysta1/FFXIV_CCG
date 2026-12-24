"""行为克隆训练损失的统一装配入口。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from ccg_contracts.training import ActionQualityLossConfig, ValuePreferenceConfig
from ccg_kernels.losses.action_quality import action_quality_sample_weights
from ccg_kernels.losses.primary import primary_loss
from ccg_kernels.losses.value_preference import compute_value_preference_loss
from ccg_kernels.mtp.prediction import mtp_loss
from ccg_kernels.pytorch.backend import torch


@dataclass(frozen=True)
class AuxiliaryLoss:
    """一个可插拔的训练辅助项；weight 为零时不执行计算。"""

    metric_name: str
    weight: float
    compute: Callable[
        [Mapping[str, torch.Tensor], Mapping[str, object], torch.Tensor], torch.Tensor
    ]


@dataclass(frozen=True)
class LossBreakdown:
    """保留原始辅助损失，便于指标记录；total 才参与反向传播。"""

    total: torch.Tensor
    primary: torch.Tensor
    auxiliary: dict[str, torch.Tensor]


def configured_auxiliary_losses(
    *, value_preference: ValuePreferenceConfig | None = None,
) -> tuple[AuxiliaryLoss, ...]:
    """集中注册可选辅助项；关闭的项不参与计算。"""
    config = value_preference or ValuePreferenceConfig()
    return (
        AuxiliaryLoss(
            metric_name="value_preference_loss",
            weight=config.loss_weight if config.enabled else 0.0,
            compute=lambda output, batch, sample_weights: compute_value_preference_loss(
                output["logits"], batch, config, sample_weights,
            ),
        ),
    )


def compose_training_loss(
    output: Mapping[str, torch.Tensor],
    batch: Mapping[str, object],
    auxiliary_losses: Sequence[AuxiliaryLoss] = (),
    *,
    action_quality: ActionQualityLossConfig | None = None,
    mtp_weight: float | None = None,
) -> LossBreakdown:
    """组合主交叉熵、固定权重辅助项和按更新步调度的 MTP。"""
    sample_weights = action_quality_sample_weights(
        batch, action_quality or ActionQualityLossConfig()
    )
    primary = primary_loss(output, batch, sample_weights)
    total = primary
    auxiliary: dict[str, torch.Tensor] = {}
    for term in auxiliary_losses:
        if term.metric_name in auxiliary:
            raise ValueError(f"duplicate auxiliary loss metric: {term.metric_name}")
        if term.weight < 0:
            raise ValueError(
                f"auxiliary loss weight must be non-negative: {term.metric_name}"
            )
        if term.weight > 0:
            value = term.compute(output, batch, sample_weights)
            total = total + term.weight * value
        else:
            value = primary.new_zeros(())
        auxiliary[term.metric_name] = value
    if mtp_weight is not None:
        # 预热首步权重为零，仍记录原始损失，但避免优化器对 MTP 参数做权重衰减。
        auxiliary["mtp_loss"] = mtp_loss(output["mtp_logits"], batch["mtp_targets"])
        if mtp_weight:
            total = total + mtp_weight * auxiliary["mtp_loss"]
    return LossBreakdown(total=total, primary=primary, auxiliary=auxiliary)
