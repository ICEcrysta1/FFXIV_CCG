"""TensorBoard 网页服务、模型选择与训练进程生命周期测试。"""

import os
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import pytest
from ccg_config.json import write_json
from ccg_config.yaml import write_yaml
from ccg_contracts import policy as policy_config
from ccg_contracts.tensorboard import TensorBoardConfig
from ccg_tensorboard import server as tensorboard_server


def test_server_uses_dotenv_selected_model_tensorboard_root(
    monkeypatch,
    tmp_path,
):
    model_root = tmp_path / "config" / "models"
    model_config = model_root / "black_mage" / "artzip" / "config.yaml"
    training_config = model_config.with_name("training.yaml")
    write_yaml(model_config, {
        "output_dir": "artifacts/checkpoints/black_mage/artzip_bc",
        "training_config": training_config.name,
    })
    write_yaml(training_config, {"training": {"tensorboard": {"enabled": True}}})
    (tmp_path / ".env").write_text(
        "FFXIV_JOB_TAG=black_mage\n"
        "FFXIV_MODEL_VARIANT=artzip\n"
        "TENSORBOARD_PORT=6017\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("FFXIV_JOB_TAG", raising=False)
    monkeypatch.delenv("FFXIV_MODEL_VARIANT", raising=False)
    monkeypatch.delenv("TENSORBOARD_PORT", raising=False)
    monkeypatch.setattr(policy_config, "POLICY_MODEL_ROOT", model_root)
    monkeypatch.setattr("ccg_config.project.PROJECT_ROOT", tmp_path)
    calls = {}

    def fake_call(command, *, cwd):
        calls["command"] = command
        calls["cwd"] = cwd
        return 0

    monkeypatch.setattr(tensorboard_server.subprocess, "call", fake_call)

    assert tensorboard_server.start() == 0

    command = calls["command"]
    expected_root = (
        tmp_path
        / "artifacts"
        / "checkpoints"
        / "black_mage"
        / "artzip_tensorboard"
    )
    assert Path(command[4]) == expected_root
    assert command[-1] == "6017"
    assert calls["cwd"] == tmp_path

    started = []
    opened = []
    monkeypatch.setattr(
        tensorboard_server,
        "_start_background",
        lambda *, port, log_dir: started.append((port, log_dir)),
    )
    monkeypatch.setattr(tensorboard_server.webbrowser, "open", opened.append)
    options = {"background": True, "open_browser": True, "if_enabled": True}
    assert tensorboard_server.start(**options) == 0
    assert started == [(6017, expected_root)]
    assert opened == ["http://127.0.0.1:6017"]

    write_yaml(training_config, {"training": {"tensorboard": {"enabled": False}}})
    assert tensorboard_server.start(**options) == 0
    assert len(started) == 1


def test_server_does_not_import_training_package(monkeypatch, tmp_path):
    import builtins
    import importlib.util

    original_import = builtins.__import__

    def check_import(name, *args, **kwargs):
        assert name.partition(".")[0] != "ccg_training", f"unexpected training dependency: {name}"
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", check_import)
    spec = importlib.util.spec_from_file_location("_tensorboard_scope_test", tensorboard_server.__file__)
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)
    monkeypatch.setattr(policy_config, "POLICY_MODEL_ROOT", tmp_path)
    config = tmp_path / "black_mage" / "artzip" / "config.yaml"
    write_yaml(config, {"training": {"tensorboard": {"enabled": False}}})
    monkeypatch.setattr(server, "resolve_tensorboard_port", lambda: 6017)
    assert server.start(config=config, if_enabled=True) == 0


def test_explicit_logdir_works_without_a_model_configuration(monkeypatch, tmp_path):
    log_dir = tmp_path / "events"
    monkeypatch.setattr(
        tensorboard_server, "resolve_policy_model",
        lambda *_args: pytest.fail("已指定事件目录，无需读取模型 YAML"),
    )
    monkeypatch.setattr(tensorboard_server, "resolve_tensorboard_port", lambda: 6017)
    foreground = Mock(return_value=0)
    monkeypatch.setattr(tensorboard_server.subprocess, "call", foreground)

    assert tensorboard_server.start(logdir=log_dir) == 0
    assert log_dir.is_dir()
    assert foreground.call_args.args[0][4] == str(log_dir)


def test_background_server_waits_for_readiness(monkeypatch, tmp_path):
    monkeypatch.setattr("ccg_config.project.PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        tensorboard_server, "_check_existing_service", lambda _port, _log_dir: False
    )
    checks = iter((False, True))
    monkeypatch.setattr(tensorboard_server, "_is_ready", lambda _port: next(checks))
    monkeypatch.setattr(tensorboard_server.time, "sleep", lambda _seconds: None)
    calls = []
    records = []
    monkeypatch.setattr(
        tensorboard_server,
        "_write_record",
        lambda port, log_dir, pid: records.append((port, log_dir, pid)),
    )

    class FakeProcess:
        pid = 42

        def poll(self):
            return None

    def fake_popen(command, **kwargs):
        calls.append((command, kwargs))
        return FakeProcess()

    monkeypatch.setattr(tensorboard_server.subprocess, "Popen", fake_popen)
    tensorboard_server._start_background(port=6017, log_dir=tmp_path)
    assert len(calls) == 1
    assert calls[0][1]["cwd"] == tmp_path
    assert records == [(6017, tmp_path, 42)]


def test_training_monitor_closes_worker_pipe_and_reaps_on_error(monkeypatch, tmp_path):
    monkeypatch.setattr(tensorboard_server, "resolve_tensorboard_port", lambda: 6017)
    monkeypatch.setattr(tensorboard_server, "_check_existing_service", lambda *_args: False)
    monkeypatch.setattr(tensorboard_server, "_is_ready", lambda _port: True)
    monkeypatch.setattr(tensorboard_server, "_record_path", lambda _port: tmp_path / "service.json")
    monkeypatch.setattr(tensorboard_server.webbrowser, "open", lambda _url: True)
    process = Mock(pid=42)
    process.poll.return_value = None
    popen = Mock(return_value=process)
    monkeypatch.setattr(tensorboard_server.subprocess, "Popen", popen)

    with pytest.raises(RuntimeError, match="training failed"), tensorboard_server.training_monitor(
        TensorBoardConfig(enabled=True), tmp_path,
    ):
        assert popen.call_args.args[0] == [
            tensorboard_server.sys.executable, "-m", "ccg_tensorboard.server",
            "--port", "6017", "--logdir", str(tmp_path),
        ]
        assert popen.call_args.kwargs["stdin"] == tensorboard_server.subprocess.PIPE
        assert tensorboard_server._read_record(6017)["pid"] == 42
        raise RuntimeError("training failed")
    process.stdin.close.assert_called_once()
    process.wait.assert_called_once()
    process.terminate.assert_not_called()


def test_existing_server_must_match_event_directory(monkeypatch, tmp_path):
    record = tmp_path / "server.json"
    write_json(record, {"pid": os.getpid(), "log_dir": "C:/old-model"})
    monkeypatch.setattr(tensorboard_server, "_record_path", lambda _port: record)
    monkeypatch.setattr(tensorboard_server, "_is_ready", lambda _port: True)

    with pytest.raises(RuntimeError, match="当前模型需要"):
        tensorboard_server._check_existing_service(6017, tmp_path / "new-model")

    tensorboard_server._write_record(6017, tmp_path / "new-model", os.getpid())
    assert tensorboard_server._check_existing_service(6017, tmp_path / "new-model")

    write_json(record, {"pid": 0, "log_dir": "C:/old-model"})
    with pytest.raises(RuntimeError, match="无法确认"):
        tensorboard_server._check_existing_service(6017, tmp_path / "new-model")

    record.unlink()
    with pytest.raises(RuntimeError, match="无法确认"):
        tensorboard_server._check_existing_service(6017, tmp_path / "new-model")


def test_ready_check_uses_tensorboard_plugins_route(monkeypatch):
    requested = []

    def fake_urlopen(url, *, timeout):
        requested.append((url, timeout))
        return BytesIO(b"{}")

    monkeypatch.setattr(tensorboard_server.urllib.request, "urlopen", fake_urlopen)
    assert tensorboard_server._is_ready(6017)
    assert requested == [("http://127.0.0.1:6017/data/plugins_listing", 0.5)]


def test_background_server_reports_early_exit(monkeypatch, tmp_path):
    monkeypatch.setattr("ccg_config.project.PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        tensorboard_server, "_check_existing_service", lambda _port, _log_dir: False
    )
    monkeypatch.setattr(tensorboard_server, "_is_ready", lambda _port: False)

    class FakeProcess:
        def poll(self):
            return 1

    def fake_popen(_command, **kwargs):
        kwargs["stdout"].write("port already in use\n")
        kwargs["stdout"].flush()
        return FakeProcess()

    monkeypatch.setattr(tensorboard_server.subprocess, "Popen", fake_popen)
    with pytest.raises(RuntimeError, match="port already in use"):
        tensorboard_server._start_background(port=6017, log_dir=tmp_path)


def test_owned_worker_closes_tensorboard_when_parent_exits(monkeypatch, tmp_path):
    record = tmp_path / "server.json"
    write_json(record, {"pid": os.getpid()})
    monkeypatch.setattr(tensorboard_server, "_record_path", lambda _port: record)
    monkeypatch.setattr(tensorboard_server.select, "select", lambda *_args: ([0], [], []))
    child = Mock(stdin=None)
    child.poll.return_value = None
    monkeypatch.setattr(tensorboard_server.subprocess, "Popen", lambda *_args, **_kwargs: child)
    assert tensorboard_server._run_owned_worker(6017, tmp_path) == 0
    child.terminate.assert_called_once()
    child.wait.assert_called_once()
    assert not record.exists()


def test_training_reuses_existing_service_without_owning_it(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(tensorboard_server, "resolve_tensorboard_port", lambda: 6017)
    monkeypatch.setattr(tensorboard_server, "_check_existing_service", lambda *_args: True)
    monkeypatch.setattr(tensorboard_server, "_stop", lambda *_args: pytest.fail("不能关闭其他入口的进程"))
    monkeypatch.setattr(tensorboard_server.subprocess, "Popen", lambda *_args, **_kwargs: pytest.fail("应复用同目录服务"))
    monkeypatch.setattr(tensorboard_server.webbrowser, "open", lambda _url: True)
    with tensorboard_server.training_monitor(TensorBoardConfig(enabled=True), tmp_path):
        assert "已在 http://127.0.0.1:6017 运行" in capsys.readouterr().out
