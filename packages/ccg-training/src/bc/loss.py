"""行为克隆训练损失的统一装配入口。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ccg_contracts.training import ValuePreferenceConfig
from ccg_kernels.losses.primary import primary_loss
from ccg_kernels.losses.value_preference import compute_value_preference_loss
from ccg_kernels.mtp.prediction import mtp_loss
from ccg_kernels.pytorch.backend import torch


@dataclass(frozen=True)
class LossBreakdown:
    """保留原始辅助损失，便于指标记录；total 才参与反向传播。"""

    total: torch.Tensor
    primary: torch.Tensor
    auxiliary: dict[str, torch.Tensor]


def compose_training_loss(
    output: Mapping[str, torch.Tensor],
    batch: Mapping[str, object],
    *,
    value_preference: ValuePreferenceConfig,
    mtp_weight: float | None = None,
) -> LossBreakdown:
    """组合主交叉熵、固定权重辅助项和按更新步调度的 MTP。"""
    primary = primary_loss(output, batch)
    total = primary
    weight = value_preference.effective_weight
    if weight:
        value = compute_value_preference_loss(output["logits"], batch, value_preference)
        total = total + weight * value
    else:
        value = primary.new_zeros(())
    auxiliary = {"value_preference_loss": value}
    if mtp_weight is not None:
        # 预热首步权重为零，仍记录原始损失，但避免优化器对 MTP 参数做权重衰减。
        auxiliary["mtp_loss"] = mtp_loss(output["mtp_logits"], batch["mtp_targets"])
        if mtp_weight:
            total = total + mtp_weight * auxiliary["mtp_loss"]
    return LossBreakdown(total=total, primary=primary, auxiliary=auxiliary)
