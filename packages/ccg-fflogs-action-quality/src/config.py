"""复用项目环境变量和模型 YAML，解析桥接运行参数。"""

from __future__ import annotations

import math
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from common.configuration.environment import (
    load_root_dotenv,
    resolve_positive_worker_count,
    resolve_project_path,
)
from common.configuration.yaml import load_yaml_mapping
from common.data.layout import find_source_stage
from common.policy.config import (
    PROJECT_ROOT,
    load_policy_config,
    resolve_policy_model_config_path,
)

RUNTIME = Path(__file__).parent / "runtime" / "pool.cjs"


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


def node_environment() -> dict[str, str]:
    """离线分析进程无需继承 FFLogs 下载凭据。"""
    return {key: value for key, value in os.environ.items()
            if key not in {"FFLOGS_V2_CLIENT_ID", "FFLOGS_V2_CLIENT_SECRET"}}


def annotation_worker_count(config: BridgeConfig, task_count: int) -> int:
    """按机器容量限制并发；每工作线程预留约 768 MiB 的启动空间。"""
    cpu_count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    return min(config.max_workers, max(1, task_count), max(1, cpu_count),
               max(1, config.memory_budget_mb // 768))


def load_bridge_config() -> BridgeConfig:
    """分析器路径和超时由 YAML 管理，机器并发数从 .env 读取。"""
    load_root_dotenv(PROJECT_ROOT)
    raw = load_yaml_mapping(PROJECT_ROOT / "config/action_quality.yaml")["bridge"]
    if "max_workers" in raw:
        raise ValueError("bridge.max_workers is removed; set ACTION_QUALITY_WORKERS in .env")
    analyzer = resolve_project_path(raw["analyzer_root"], project_root=PROJECT_ROOT)
    modules = resolve_project_path(
        os.environ.get("ACTION_QUALITY_NODE_MODULES") or analyzer / "node_modules",
        project_root=PROJECT_ROOT,
    )
    timeout = float(raw["timeout_seconds"])
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("bridge.timeout_seconds must be positive and finite")
    max_workers = resolve_positive_worker_count(
        project_root=PROJECT_ROOT, env_name="ACTION_QUALITY_WORKERS",
    )
    memory_value = os.environ.get("ACTION_QUALITY_MEMORY_MB", "2048").strip()
    if not memory_value.isdecimal() or int(memory_value) < 1:
        raise ValueError("ACTION_QUALITY_MEMORY_MB must be a positive integer")
    configured_node = os.environ.get("ACTION_QUALITY_NODE")
    local_node = PROJECT_ROOT / ".node" / "runtime" / "bin" / "node"
    node = configured_node if configured_node and configured_node != "node" else str(local_node)
    return BridgeConfig(analyzer, modules, node, timeout, max_workers, int(memory_value), _analyzer_commit(analyzer))


def default_raw_root() -> Path:
    """从模型输入阶段定位同级 raw，避免重复评估 annotated 文件。"""
    config = load_policy_config(resolve_policy_model_config_path())
    source = resolve_project_path(config["raw_data_dir"], project_root=PROJECT_ROOT)
    stage = find_source_stage(source)
    if stage is None or stage.name == "raw":
        return source
    return stage.with_name("raw") / source.relative_to(stage)
