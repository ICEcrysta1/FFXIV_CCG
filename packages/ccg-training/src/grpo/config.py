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
    """控制离线 GRPO 损失、优化和 checkpoint 保存。"""

    max_iterations: int = 10
    # 与保存轨迹中的行为策略分布使用同一解码设置。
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
            max_iterations=int(values.get("max_iterations", cls.max_iterations)),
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
            tensorboard=TensorBoardConfig.from_mapping(values.get("tensorboard")),
        )

    def __post_init__(self) -> None:
        if self.max_iterations < 1:
            raise ValueError("grpo.max_iterations must be >= 1")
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


def load_grpo_run_config(path: Path) -> tuple[PolicyRunConfig, GrpoConfig]:
    """一次读取策略配置，分别构造共享运行参数与 GRPO 参数。"""
    path = Path(path).resolve()
    raw = load_policy_config(path, description="GRPO config")
    training, settings = parse_policy_run_settings(raw, config_path=path)
    if "grpo" in training:
        raise ValueError("training.grpo is removed, use the top-level grpo section")
    return PolicyRunConfig(**settings), GrpoConfig.from_mapping(raw.get("grpo"), policy_config=raw)
