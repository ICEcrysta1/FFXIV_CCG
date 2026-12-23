"""标注和命令行测试共用的输入、桥接配置和 Node 进程替身。"""

import json
import os
import shutil
import subprocess
from types import SimpleNamespace

import pytest
from ccg_fflogs_action_quality import config, runner
from ccg_fflogs_action_quality.node_pool import NodePool
from ccg_runtime.json_io import atomic_write_json


@pytest.fixture
def raw_file(tmp_path):
    source = tmp_path / "black_mage/raw/FRU/00-10/fight.json.br"
    atomic_write_json(source, {
        "source_id": 2, "fight_id": 5, "events_complete": True,
        "friendlies": [{"id": 2, "type": "BlackMage"}],
        "events": [{"type": "cast", "timestamp": 123, "ability": {"guid": 152}}],
        "ranking": {"percentile": 3.4}, "player_name": "中文玩家",
    })
    return source


@pytest.fixture
def bridge_config(tmp_path):
    return config.BridgeConfig(tmp_path / "engine", tmp_path / "deps", "node", 30, 2)


def fake_process(monkeypatch, *, error=False, wrong_source=False, schema=2,
                 origin="pull_start", mutate=None):
    def run(arguments, **kwargs):
        assert arguments[1:] == [str(runner.RUNTIME)]
        request = json.loads(kwargs["input"])
        assert "FFLOGS_V2_CLIENT_SECRET" not in kwargs["env"]
        analysis = {
            "schema_version": schema, "bridge_version": 4, "status": "annotated",
            "training_ready": False,
            "source": {
                "report_code": "wrong" if wrong_source else None,
                "fight_id": 5,
            },
            "engine": {"commit": "test-commit"},
            "time_basis": {"unit": "ms", "origin": origin, "report_offset_ms": 1000},
            "actor": {"id": str(request["source_id"])},
            "module_errors": ["failed"] if error else [],
            "fight_labels": [{"severity": "medium"}, {"severity": None}],
            "action_labels": [{"severity": None}],
        }
        if mutate is not None:
            mutate(analysis)
        return SimpleNamespace(returncode=0, stdout=json.dumps(analysis), stderr="")
    monkeypatch.setattr(runner, "_run_node", run)

    def pooled(_pool, request, *, stop=None):
        environment = {key: value for key, value in os.environ.items()
                       if key not in {"FFLOGS_V2_CLIENT_ID", "FFLOGS_V2_CLIENT_SECRET"}}
        return json.loads(run([None, str(runner.RUNTIME)],
                              input=json.dumps(request), env=environment).stdout)

    monkeypatch.setattr(NodePool, "annotate", pooled)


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

    monkeypatch.setattr(runner.subprocess, "Popen", launch)
    yield processes
    for process in processes:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=5)
