"""下载模块入口、参数分发和会话管理。"""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from ccg_cli import download as cli
from ccg_cli import menu


def test_module_help_runs_without_credentials():
    process_env = dict(os.environ)
    process_env.pop("FFLOGS_V2_CLIENT_ID", None)
    process_env.pop("FFLOGS_V2_CLIENT_SECRET", None)
    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-B", "-m", "ccg_cli", "--action", "fflogs", "--help"],
        cwd=Path(__file__).resolve().parents[3],
        env=process_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "{single,batch,encounters}" in result.stdout
    assert "FFLogs 战斗数据拉取" in result.stdout


@pytest.mark.parametrize("arguments, command, expected", [
    (["single", "https://www.fflogs.com/reports/ABC123?fight=last&source=1"],
     "single", {"url": "https://www.fflogs.com/reports/ABC123?fight=last&source=1"}),
    (["single", "--report", "ABC123", "--fight", "33", "--source", "1", "--mode", "damage-only"],
     "single", {"report": "ABC123", "fight_id": 33, "source_id": 1, "mode": "damage-only"}),
    (["batch", "-e", "1079", "--mode", "events-only", "--output", "raw/FRU"],
     "batch", {"encounter": 1079, "mode": "events-only", "metric": "rdps", "spec_name": None, "partition": None}),
    (["batch", "-e", "1079", "--count", "203", "--partition", "25", "--output", "raw/FRU", "--spec-name", "Machinist"],
     "batch", {"count": 203, "partition": 25, "output": Path("raw/FRU"), "spec_name": "Machinist"}),
    (["batch", "FRU", "--count", "200"],
     "batch", {"encounter": 1079, "count": 200, "spec_name": None}),
    (["batch", "65", "--count", "200"],
     "batch", {"encounter": 1079, "count": 200, "spec_name": None}),
    (["encounters", "-z", "39"], "encounters", {"zone": 39}),
])
def test_cli_dispatch_preserves_arguments(monkeypatch, arguments, command, expected):
    monkeypatch.setattr(cli, "load_root_dotenv", lambda: None)
    monkeypatch.setenv("FFLOGS_V2_CLIENT_ID", "test-id")
    monkeypatch.setenv("FFLOGS_V2_CLIENT_SECRET", "test-secret")
    closed = []
    credentials = []
    clients = []
    def make_client(*args, **kwargs):
        credentials.append((args, kwargs))
        client = SimpleNamespace(
            server_region=kwargs.get("server_region"), cancel=lambda: None,
            close=lambda: closed.append(True),
        )
        clients.append(client)
        return client
    monkeypatch.setattr(cli, "FFLogsV2Client", make_client)
    monkeypatch.setattr(cli.signal, "signal", lambda *args: None)
    calls = []
    monkeypatch.setattr(cli, "resolve_batch_target", lambda alias: (1079, Path("raw/FRU")))
    for name, function in (("single", "download_single"), ("batch", "download_batch"),
                           ("encounters", "_show_encounters")):
        monkeypatch.setattr(
            cli, function,
            lambda actual_client, name=name, **args: calls.append((name, actual_client, args)),
        )
    assert menu.main(["--action", "fflogs", *arguments]) == 0
    region = "CN" if command == "batch" else None
    assert credentials == [(("test-id", "test-secret"), {"server_region": region})]
    (actual_command, actual_client, args), = calls
    assert actual_command == command
    assert actual_client is clients[0]
    assert closed == [True]
    assert expected.items() <= args.items()


def test_cli_closes_http_session_when_download_fails(monkeypatch):
    arguments = ["batch", "-e", "98", "--output", "raw/FRU"]
    monkeypatch.setattr(cli, "load_root_dotenv", lambda: None)
    monkeypatch.setenv("FFLOGS_V2_CLIENT_ID", "test-id")
    monkeypatch.setenv("FFLOGS_V2_CLIENT_SECRET", "test-secret")
    closed = []
    monkeypatch.setattr(
        cli, "FFLogsV2Client",
        lambda *args, **kwargs: SimpleNamespace(cancel=lambda: None, close=lambda: closed.append(True)),
    )
    monkeypatch.setattr(cli.signal, "signal", lambda *args: None)

    def fail_download(*args, **kwargs):
        raise RuntimeError("下载失败")

    monkeypatch.setattr(cli, "download_batch", fail_download)

    with pytest.raises(RuntimeError, match="下载失败"):
        menu.run_download(arguments)
    assert closed == [True]


@pytest.mark.parametrize("download_raises", [False, True])
def test_batch_interrupt_exits_with_130_after_closing_client(monkeypatch, download_raises):
    arguments = ["batch", "-e", "1079", "--output", "raw/FRU"]
    monkeypatch.setattr(cli, "load_root_dotenv", lambda: None)
    monkeypatch.setenv("FFLOGS_V2_CLIENT_ID", "test-id")
    monkeypatch.setenv("FFLOGS_V2_CLIENT_SECRET", "test-secret")
    lifecycle = []
    clients = []
    callbacks = []
    previous_handler = object()

    def make_client(*_args, server_region):
        client = SimpleNamespace(
            server_region=server_region,
            cancel=lambda: lifecycle.append("cancel"),
            close=lambda: lifecycle.append("close"),
        )
        clients.append(client)
        return client

    def set_handler(_signal, callback):
        callbacks.append(callback)
        return previous_handler

    def interrupt_download(*_args, **_kwargs):
        callbacks[0](None, None)
        if download_raises:
            raise RuntimeError("下载已取消")

    monkeypatch.setattr(cli, "FFLogsV2Client", make_client)
    monkeypatch.setattr(cli.signal, "signal", set_handler)
    monkeypatch.setattr(cli, "download_batch", interrupt_download)
    assert menu.main(["--action", "fflogs", *arguments]) == 130
    assert [client.server_region for client in clients] == ["CN"]
    assert lifecycle == ["cancel", "close"]
    assert callbacks[1:] == [previous_handler]


@pytest.mark.parametrize("option,value", [
    ("--count", "0"), ("--count", "-1"), ("--max-pages", "0"),
    ("--partition", "0"), ("--partition", "-1"), ("--partition", "-2"), ("--bracket", "-1"),
])
def test_batch_invalid_limits_fail_before_authentication(monkeypatch, option, value):
    arguments = ["batch", "-e", "1079", "--output", "raw/FRU", option, value]
    def unexpected_auth():
        pytest.fail("无效参数不应读取凭证或请求 API")
    monkeypatch.setattr(cli, "load_root_dotenv", unexpected_auth)
    with pytest.raises(SystemExit) as error:
        menu.run_download(arguments)
    assert error.value.code == 2


@pytest.mark.parametrize("arguments", [
    ["batch", "-e", "1079"],
    ["batch", "FRU", "-e", "1079"],
    ["batch", "FRU", "-o", "raw/FRU"],
    ["batch", "-z", "39"],
    ["single", "https://www.fflogs.com/reports/ABC123", "--report", "ABC123"],
    ["single", "--report", "ABC123", "--output", "file.json.br", "--output-dir", "raw"],
])
def test_invalid_target_fails_before_authentication(monkeypatch, arguments):
    monkeypatch.setattr(cli, "load_root_dotenv", lambda: pytest.fail("无效目标不应读取凭证"))
    with pytest.raises(SystemExit) as error:
        menu.run_download(arguments)
    assert error.value.code == 2
