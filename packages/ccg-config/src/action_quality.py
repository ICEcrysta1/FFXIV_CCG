"""动作质量分析器的桥接配置与训练损失权重。"""

from __future__ import annotations

import math
import os
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from . import project
from .project import (
    load_root_dotenv,
    load_yaml_mapping,
    resolve_env_int,
    resolve_env_path,
    resolve_project_path,
)


@dataclass(frozen=True)
class BridgeConfig:
    analyzer_root: Path
    node_modules: Path
    node: str
    timeout: float
    max_workers: int
    memory_budget_mb: int = 2048
    analyzer_commit: str | None = None


def _analyzer_commit(root: Path) -> str | None:
    """预检和写入共用批次启动时确认的干净版本。"""
    try:
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain=v2", "--branch", "--untracked-files=normal"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    lines = status.stdout.splitlines()
    if status.returncode or any(not line.startswith("# ") for line in lines):
        return None
    for line in lines:
        if line.startswith("# branch.oid "):
            commit = line.removeprefix("# branch.oid ")
            return None if commit == "(initial)" else commit
    return None


def load_bridge_config() -> BridgeConfig:
    """分析器路径和超时由 YAML 管理，机器并发数从 .env 读取。"""
    load_root_dotenv()
    raw = load_yaml_mapping(project.PROJECT_ROOT / "config/action_quality.yaml")["bridge"]
    if "max_workers" in raw:
        raise ValueError("bridge.max_workers is removed; set ACTION_QUALITY_WORKERS in .env")
    analyzer = resolve_project_path(raw["analyzer_root"])
    modules = resolve_env_path("ACTION_QUALITY_NODE_MODULES") or analyzer / "node_modules"
    timeout = float(raw["timeout_seconds"])
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("bridge.timeout_seconds must be positive and finite")
    max_workers = resolve_env_int("ACTION_QUALITY_WORKERS", default=1)
    memory_mb = resolve_env_int("ACTION_QUALITY_MEMORY_MB", default=2048)
    configured_node = os.environ.get("ACTION_QUALITY_NODE")
    local_node = project.PROJECT_ROOT / ".node" / "runtime" / "bin" / "node"
    node = configured_node if configured_node and configured_node != "node" else str(local_node)
    return BridgeConfig(analyzer, modules, node, timeout, max_workers, memory_mb, _analyzer_commit(analyzer))


@dataclass(frozen=True)
class ActionQualityLossConfig:
    """按日志排名衰减错误动作的正向学习权重。"""

    enabled: bool = False
    scale: float = 0.6
    exponent: float = 4.0
    severity_weights: tuple[float, float, float] = (0.25, 0.5, 1.0)


def parse_action_quality_loss_config(
    training: Mapping[str, object],
    quality: object,
) -> ActionQualityLossConfig:
    """从同一份已合并模型配置读取曲线与职业等级映射。"""
    raw = training.get("action_quality_loss")
    if raw is None:
        return ActionQualityLossConfig()
    if not isinstance(raw, Mapping):
        raise TypeError("training.action_quality_loss must be a mapping")
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise TypeError("training.action_quality_loss.enabled must be boolean")
    if not enabled:
        return ActionQualityLossConfig()

    decay = raw.get("percentile_decay")
    if not isinstance(decay, Mapping):
        raise TypeError("training.action_quality_loss.percentile_decay must be a mapping")
    if decay.get("function") != "exp_negative_power":
        raise ValueError("training.action_quality_loss.percentile_decay.function must be exp_negative_power")
    scale = _positive_number(decay.get("scale"), "training.action_quality_loss.percentile_decay.scale")
    exponent = _positive_number(
        decay.get("exponent"), "training.action_quality_loss.percentile_decay.exponent"
    )

    if not isinstance(quality, Mapping):
        raise TypeError("action_quality must be a mapping when action quality loss is enabled")
    weights = quality.get("severity_weights")
    if not isinstance(weights, Mapping):
        raise TypeError("action_quality.severity_weights must be a mapping")
    severity_weights = tuple(
        _severity_weight(weights.get(level), f"action_quality.severity_weights.{level}")
        for level in ("minor", "medium", "major")
    )
    return ActionQualityLossConfig(
        enabled=True,
        scale=scale,
        exponent=exponent,
        severity_weights=severity_weights,
    )


def _positive_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and > 0")
    return number


def _severity_weight(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must be finite and within [0, 1]")
    return number
