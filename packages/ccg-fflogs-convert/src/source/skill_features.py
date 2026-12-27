"""raw 转换阶段的技能特征与真实执行指标读取。"""

from __future__ import annotations

import math

from ccg_contracts.game import JobConfig
from ccg_runtime.data.numeric import skill_feature_row

SKILL_HISTORY_FIELDS = tuple(sorted((
    "skill_id", "skill_key", "skill_name", "potency", "value", "kind",
    "actual_mp_cost", "cast_time", "gcd_window", "is_legal", "invalid_reason",
    "next_cooldown_seconds", "available_charges", "max_charges",
    "job_resources_consumed",
)))
SKILL_NUMERIC_FEATURES = (
    "actual_mp_cost", "cast_time.seconds", "gcd_window.seconds",
    "is_legal", "kind", "max_charges", "potency",
)


def extract_execution_metric(
    metrics: dict[str, object],
    *,
    feature_name: str,
    context: str,
) -> float:
    """从真实执行 metadata 读取原始指标，禁止改从模型状态两段推导结果。"""
    value = metrics.get(feature_name) if isinstance(metrics, dict) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{context} execution metric {feature_name!r} must be finite numeric")
    return float(value)


def derive_skill_feature_names(job: JobConfig) -> tuple[str, ...]:
    """由稳定技能字段和职业资源定义推导，空历史也有同一宽度。"""
    resource_names = tuple(
        f"job_resources_consumed.{key}" for key in job.resource_limits
    )
    return tuple(sorted((*SKILL_NUMERIC_FEATURES, *resource_names)))


def build_skill_feature_matrix(rows: list[dict[str, object]], *, feature_names: tuple[str, ...], dtype):
    from ccg_kernels.pytorch.backend import torch

    return torch.tensor(
        [skill_feature_row(row, feature_names) for row in rows], dtype=dtype,
    ).reshape(len(rows), len(feature_names))
