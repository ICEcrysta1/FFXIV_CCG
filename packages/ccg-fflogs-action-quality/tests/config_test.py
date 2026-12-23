"""验证标注配置、并发预算与默认数据目录。"""

from subprocess import CompletedProcess

import pytest
from ccg_config.project import PROJECT_ROOT
from ccg_fflogs_action_quality import config
from ccg_runtime.data.json_io import atomic_write_json

from tests import _action_quality_fixtures as fixtures
from training.config import load_run_config

bridge_config = fixtures.bridge_config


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


def test_annotation_concurrency_respects_cpu_memory_and_pending(bridge_config, monkeypatch):
    from dataclasses import replace

    monkeypatch.setattr(config.os, "sched_getaffinity", lambda _pid: set(range(8)))
    settings = replace(bridge_config, max_workers=32, memory_budget_mb=2048)
    assert config.annotation_worker_count(settings, 50) == 2
    assert config.annotation_worker_count(replace(settings, memory_budget_mb=3072), 50) == 4
    assert config.annotation_worker_count(settings, 2) == 2
    assert config.annotation_worker_count(replace(settings, memory_budget_mb=256), 50) == 1
    monkeypatch.setattr(config.os, "sched_getaffinity", lambda _pid: {0, 1})
    assert config.annotation_worker_count(settings, 50) == 2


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


@pytest.mark.parametrize("input_stage,expected", [
    ("raw", "raw"),
    ("annotated", "raw"),
    ("annotated/FRU/00-10", "raw/FRU/00-10"),
])
def test_default_analysis_input_uses_raw_stage(tmp_path, monkeypatch, input_stage, expected):
    monkeypatch.setattr("ccg_config.project.PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(config, "load_policy_config", lambda: {
        "raw_data_dir": f"data/human/job/black_mage/{input_stage}",
    })
    assert config.default_raw_root() == tmp_path / "data/human/job/black_mage" / expected


def test_artzip_model_defaults_to_annotated_for_conversion_and_training(monkeypatch):
    manifest = PROJECT_ROOT / "config/models/black_mage/artzip/config.yaml"
    run = load_run_config(manifest)
    assert run.raw_data_dir == PROJECT_ROOT / "data/human/job/black_mage/annotated"
    monkeypatch.setenv("FFXIV_JOB_TAG", "black_mage")
    monkeypatch.setenv("FFXIV_MODEL_VARIANT", "artzip")
    assert config.default_raw_root() == PROJECT_ROOT / "data/human/job/black_mage/raw"
