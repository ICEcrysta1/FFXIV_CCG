"""GRPO 后训练配置及其解析。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from ccg_contracts.optimizer import OptimizerConfig, parse_optimizer_settings
from ccg_contracts.policy import (
    PolicyRunConfig,
    load_policy_config,
    parse_policy_run_settings,
)
from ccg_contracts.tensorboard import TensorBoardConfig


@dataclass(frozen=True)
class GrpoConfig:
    """控制 GRPO rollout、损失和优化参数。"""

    group_size: int = 16
    prompt_batch_size: int = 1
    max_iterations: int = 10
    # None 表示跟随每个 raw 场景自身的战斗结束时间；也可配置统一秒数上限。
    max_duration_seconds: float | None = None
    # 提高 rollout 的采样温度，避免动作分布过早塌缩到少数动作。
    temperature: float = 1.3
    top_p: float = 1.0
    inner_updates: int = 1
    minibatch_size: int = 64
    learning_rate: float = 1e-6
    weight_decay: float = 0.0
    warmup_steps: int = 20
    clip_low: float = 0.2
    clip_high: float = 0.2
    kl_coefficient: float = 0.001
    greedy_guard_tolerance: float = 0.0
    advantage_scale_floor_ratio: float = 0.1
    advantage_clip: float = 5.0
    tensorboard: TensorBoardConfig = field(default_factory=TensorBoardConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)

    @classmethod
    def from_mapping(
        cls,
        raw: Mapping[str, object] | None = None,
        *,
        policy_config: Mapping[str, object] | None = None,
    ) -> GrpoConfig:
        """从拆分后的 `grpo` mapping 构造并校验配置。"""
        values = {} if raw is None else raw
        if not isinstance(values, Mapping):
            raise TypeError("grpo must be a mapping")
        return cls(
            group_size=int(values.get("group_size", cls.group_size)),
            prompt_batch_size=int(
                values.get("prompt_batch_size", cls.prompt_batch_size)
            ),
            max_iterations=int(values.get("max_iterations", cls.max_iterations)),
            max_duration_seconds=(
                None
                if values.get("max_duration_seconds") is None
                else float(values["max_duration_seconds"])
            ),
            temperature=float(values.get("temperature", cls.temperature)),
            top_p=float(values.get("top_p", cls.top_p)),
            inner_updates=int(values.get("inner_updates", cls.inner_updates)),
            minibatch_size=int(values.get("minibatch_size", cls.minibatch_size)),
            **parse_optimizer_settings(
                {} if policy_config is None else policy_config,
                stage="grpo",
                legacy=values,
                default_learning_rate=cls.learning_rate,
                default_weight_decay=cls.weight_decay,
                default_warmup_steps=cls.warmup_steps,
            ),
            clip_low=float(values.get("clip_low", cls.clip_low)),
            clip_high=float(values.get("clip_high", cls.clip_high)),
            kl_coefficient=float(
                values.get("kl_coefficient", cls.kl_coefficient)
            ),
            greedy_guard_tolerance=float(
                values.get("greedy_guard_tolerance", cls.greedy_guard_tolerance)
            ),
            advantage_scale_floor_ratio=float(
                values.get(
                    "advantage_scale_floor_ratio",
                    cls.advantage_scale_floor_ratio,
                )
            ),
            advantage_clip=float(values.get("advantage_clip", cls.advantage_clip)),
            tensorboard=TensorBoardConfig.from_mapping(values.get("tensorboard")),
        )

    def __post_init__(self) -> None:
        if self.group_size < 2:
            raise ValueError("grpo.group_size must be >= 2")
        if self.prompt_batch_size < 1:
            raise ValueError("grpo.prompt_batch_size must be >= 1")
        if self.max_iterations < 1:
            raise ValueError("grpo.max_iterations must be >= 1")
        if self.max_duration_seconds is not None and self.max_duration_seconds <= 0.0:
            raise ValueError("grpo.max_duration_seconds must be > 0")
        if self.temperature <= 0.0:
            raise ValueError("grpo.temperature must be > 0")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("grpo.top_p must be > 0 and <= 1")
        if self.inner_updates < 1:
            raise ValueError("grpo.inner_updates must be >= 1")
        if self.minibatch_size < 1:
            raise ValueError("grpo.minibatch_size must be >= 1")
        if self.learning_rate <= 0.0:
            raise ValueError("grpo.learning_rate must be > 0")
        if self.weight_decay < 0.0:
            raise ValueError("grpo.weight_decay must be >= 0")
        if self.warmup_steps < 0:
            raise ValueError("grpo.warmup_steps must be >= 0")
        if not 0.0 <= self.clip_low < 1.0:
            raise ValueError("grpo.clip_low must be >= 0 and < 1")
        if self.clip_high < 0.0:
            raise ValueError("grpo.clip_high must be >= 0")
        if self.kl_coefficient < 0.0:
            raise ValueError("grpo.kl_coefficient must be >= 0")
        if self.greedy_guard_tolerance < 0.0:
            raise ValueError("grpo.greedy_guard_tolerance must be >= 0")
        if self.advantage_scale_floor_ratio < 0.0:
            raise ValueError(
                "grpo.advantage_scale_floor_ratio must be >= 0"
            )
        if self.advantage_clip <= 0.0:
            raise ValueError("grpo.advantage_clip must be > 0")


def load_grpo_run_config(path: Path) -> tuple[PolicyRunConfig, GrpoConfig]:
    """一次读取策略配置，分别构造共享运行参数与 GRPO 参数。"""
    path = Path(path).resolve()
    raw = load_policy_config(path, description="GRPO config")
    training, settings = parse_policy_run_settings(raw, config_path=path)
    if "grpo" in training:
        raise ValueError("training.grpo is removed, use the top-level grpo section")
    return PolicyRunConfig(**settings), GrpoConfig.from_mapping(raw.get("grpo"), policy_config=raw)
