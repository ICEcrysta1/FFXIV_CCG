"""动作质量分析器的桥接配置。"""

from __future__ import annotations

import math
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from ccg_config import project
from ccg_config.project import (
    load_root_dotenv,
    resolve_env_int,
    resolve_env_path,
    resolve_project_path,
)
from ccg_config.yaml import read_yaml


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
    raw = read_yaml(project.PROJECT_ROOT / "config/action_quality.yaml")["bridge"]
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
