"""BC 与 GRPO 共用的 TensorBoard 参数和事件目录。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path

from ccg_config.project import resolve_project_model_variant


@dataclass(frozen=True)
class TensorBoardConfig:
    """控制训练标量、模型诊断与 SummaryWriter 刷新间隔。"""

    enabled: bool = False
    log_every_steps: int = 50
    flush_secs: int = 30
    graph: bool = True
    histogram_every_steps: int = 500
    embedding_every_epochs: int = 1
    max_histogram_values: int = 4096
    pr_curves: bool = True
    pr_curve_max_samples: int = 4096

    def __post_init__(self) -> None:
        for name in ("enabled", "graph", "pr_curves"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"training.tensorboard.{name} must be a boolean")
        for name in (
            "log_every_steps", "flush_secs", "histogram_every_steps",
            "embedding_every_epochs", "max_histogram_values", "pr_curve_max_samples",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"training.tensorboard.{name} must be an integer")
            if value < 1:
                raise ValueError(f"training.tensorboard.{name} must be >= 1")

    @classmethod
    def from_mapping(
        cls,
        raw: Mapping[str, object] | None = None,
    ) -> TensorBoardConfig:
        """从 YAML mapping 构造配置并校验类型与范围。"""
        values = {} if raw is None else raw
        if not isinstance(values, Mapping):
            raise TypeError("training.tensorboard must be a mapping")

        return cls(**{item.name: values[item.name] for item in fields(cls) if item.name in values})


def resolve_tensorboard_root(output_dir: Path, model_variant: str | None) -> Path:
    """同一模型变体的 BC 与 GRPO 共用事件根目录。"""
    if not isinstance(model_variant, str) or not model_variant.strip():
        raise ValueError("TensorBoard requires a configured model_variant")
    variant = resolve_project_model_variant(explicit=model_variant)
    return Path(output_dir).resolve().parent / f"{variant}_tensorboard"
