"""验证标注的桥接配置、环境变量与分析器版本。"""

from subprocess import CompletedProcess

import pytest
from ccg_config import action_quality as config
from ccg_config.action_quality import (
    ActionQualityLossConfig,
    parse_action_quality_loss_config,
)
from ccg_config.training import load_run_config
from ccg_runtime.data.json_io import atomic_write_json


@pytest.mark.parametrize("status,expected", [
    ("# branch.oid abc123\n# branch.head main\n", "abc123"),
    ("# branch.oid abc123\n1 .M N... src/Parser.ts\n", None),
    ("# branch.oid abc123\n? src/extra.ts\n", None),
    ("# branch.oid (initial)\n", None),
])
def test_analyzer_version_requires_a_clean_tree(tmp_path, monkeypatch, status, expected):
    monkeypatch.setattr(config.subprocess, "run", lambda args, **kw: CompletedProcess(args, 0, status))
    assert config._analyzer_commit(tmp_path) == expected


def test_dotenv_reuses_loader_and_environment_wins(tmp_path, monkeypatch):
    atomic_write_json(tmp_path / "config/action_quality.yaml", {
        "bridge": {"analyzer_root": "engine", "timeout_seconds": 9},
    })
    (tmp_path / ".env").write_text(
        "ACTION_QUALITY_NODE=from-file\nACTION_QUALITY_WORKERS=2\nACTION_QUALITY_MEMORY_MB=3072\n",
        encoding="utf-8", newline="\n",
    )
    monkeypatch.setattr("ccg_config.project.PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("ACTION_QUALITY_NODE", "from-process")
    monkeypatch.delenv("ACTION_QUALITY_WORKERS", raising=False)
    monkeypatch.delenv("ACTION_QUALITY_NODE_MODULES", raising=False)
    monkeypatch.setenv("ACTION_QUALITY_MEMORY_MB", "1024")
    settings = config.load_bridge_config()
    assert settings.analyzer_commit is None
    assert settings.node == "from-process"
    assert settings.node_modules == tmp_path / "engine/node_modules"
    assert settings.timeout == 9
    assert settings.max_workers == 2
    assert settings.memory_budget_mb == 1024


@pytest.mark.parametrize("value", ["", "0", "-1", "1.5", "nan"])
def test_invalid_annotation_memory_budget_is_rejected(tmp_path, monkeypatch, value):
    atomic_write_json(tmp_path / "config/action_quality.yaml", {
        "bridge": {"analyzer_root": "engine", "timeout_seconds": 9},
    })
    monkeypatch.setattr("ccg_config.project.PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("ACTION_QUALITY_MEMORY_MB", value)
    with pytest.raises(ValueError, match="ACTION_QUALITY_MEMORY_MB"):
        config.load_bridge_config()


@pytest.mark.parametrize("configured_node", [None, "node"])
def test_bridge_defaults_to_project_node(tmp_path, monkeypatch, configured_node):
    atomic_write_json(tmp_path / "config/action_quality.yaml", {
        "bridge": {"analyzer_root": "engine", "timeout_seconds": 9},
    })
    monkeypatch.setattr("ccg_config.project.PROJECT_ROOT", tmp_path)
    if configured_node is None:
        monkeypatch.delenv("ACTION_QUALITY_NODE", raising=False)
    else:
        monkeypatch.setenv("ACTION_QUALITY_NODE", configured_node)
    assert config.load_bridge_config().node == str(tmp_path / ".node/runtime/bin/node")


def test_legacy_parallel_worker_limit_is_rejected(tmp_path, monkeypatch):
    atomic_write_json(tmp_path / "config/action_quality.yaml", {
        "bridge": {"analyzer_root": "engine", "timeout_seconds": 9, "max_workers": 0},
    })
    monkeypatch.setattr("ccg_config.project.PROJECT_ROOT", tmp_path)
    with pytest.raises(ValueError, match="ACTION_QUALITY_WORKERS"):
        config.load_bridge_config()


@pytest.mark.parametrize("value", ["0", "-1", "2.5", "many"])
def test_invalid_parallel_worker_env_is_rejected(tmp_path, monkeypatch, value):
    atomic_write_json(tmp_path / "config/action_quality.yaml", {
        "bridge": {"analyzer_root": "engine", "timeout_seconds": 9},
    })
    monkeypatch.setattr("ccg_config.project.PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("ACTION_QUALITY_WORKERS", value)
    with pytest.raises(ValueError, match="ACTION_QUALITY_WORKERS"):
        config.load_bridge_config()


def test_quality_config_uses_current_manifest_for_curve_and_severity():
    config = load_run_config("config/models/black_mage/artzip/config.yaml")
    assert config.action_quality_loss == ActionQualityLossConfig(
        enabled=True,
        scale=0.6,
        exponent=4.0,
        severity_weights=(0.25, 0.5, 1.0),
    )


def test_quality_config_rejects_invalid_curve_or_missing_severity():
    with pytest.raises(ValueError, match="function"):
        parse_action_quality_loss_config(
            {"action_quality_loss": {"percentile_decay": {"function": "unknown"}}},
            {"severity_weights": {"minor": 0.25, "medium": 0.5, "major": 1.0}},
        )
    with pytest.raises(TypeError, match="severity_weights.major"):
        parse_action_quality_loss_config(
            {"action_quality_loss": {"percentile_decay": {
                "function": "exp_negative_power", "scale": 0.6, "exponent": 4
            }}},
            {"severity_weights": {"minor": 0.25, "medium": 0.5}},
        )
