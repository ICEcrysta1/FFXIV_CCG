"""标注和命令行测试共用的输入、桥接配置和 Node 进程替身。"""

import shutil
import subprocess

import pytest
from ccg_config.json_br import write_json_br
from ccg_config.versions import (
    ACTION_QUALITY_BRIDGE_VERSION,
    ACTION_QUALITY_SCHEMA_VERSION,
)
from ccg_fflogs_action_quality import config
from ccg_fflogs_action_quality.node_pool import NodePool


@pytest.fixture
def raw_file(tmp_path):
    source = tmp_path / "black_mage/raw/FRU/00-10/fight.json.br"
    write_json_br(source, {
        "source_id": 2, "fight_id": 5, "events_complete": True,
        "friendlies": [{"id": 2, "type": "BlackMage"}],
        "events": [{"type": "cast", "timestamp": 123, "ability": {"guid": 152}}],
        "ranking": {"percentile": 3.4}, "player_name": "中文玩家",
    })
    return source


@pytest.fixture
def bridge_config(tmp_path):
    return config.BridgeConfig(tmp_path / "engine", tmp_path / "deps", "node", 30, 2, analyzer_commit="test-commit")


def fake_process(monkeypatch, *, error=False, wrong_source=False, schema=ACTION_QUALITY_SCHEMA_VERSION,
                 origin="pull_start", mutate=None):
    def annotate(_pool, request, *, stop=None):
        analysis = {
            "schema_version": schema, "bridge_version": ACTION_QUALITY_BRIDGE_VERSION, "status": "annotated",
            "training_ready": False,
            "source": {
                "report_code": "wrong" if wrong_source else None,
                "fight_id": 5,
            },
            "engine": {},
            "time_basis": {"unit": "ms", "origin": origin, "report_offset_ms": 1000},
            "actor": {"id": str(request["source_id"])},
            "module_errors": ["failed"] if error else [],
            "fight_labels": [{"severity": "medium"}, {"severity": None}],
            "action_labels": [{"severity": None}],
        }
        if mutate is not None:
            mutate(analysis)
        return analysis

    monkeypatch.setattr(NodePool, "annotate", annotate)


@pytest.fixture
def lifecycle_node():
    node = config.load_bridge_config().node
    if shutil.which(node) is None:
        pytest.skip(f"Node executable unavailable: {node}")
    return node


@pytest.fixture
def launched_nodes(monkeypatch):
    """记录本测试持有的进程句柄，失败时也只清理这些进程。"""
    original = subprocess.Popen
    processes = []

    def launch(*args, **kwargs):
        process = original(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(subprocess, "Popen", launch)
    yield processes
    for process in processes:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=5)
