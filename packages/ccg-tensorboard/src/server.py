"""启动读取项目根目录 `.env` 端口设置的 TensorBoard 本地网页。"""

from __future__ import annotations

import argparse
import json
import os
import select
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import webbrowser
from contextlib import contextmanager
from pathlib import Path

from ccg_runtime.json_io import atomic_write_json

from common.configuration.environment import (
    resolve_project_path,
    resolve_tensorboard_port,
)
from common.policy.config import (
    PROJECT_ROOT,
    resolve_policy_model_config_path,
    resolve_policy_model_variant,
)
from common.training.tensorboard import resolve_tensorboard_root


def _is_ready(port: int) -> bool:
    """只把真正响应 TensorBoard API 的本机服务视为已启动。"""
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/data/plugins_listing", timeout=0.5
        ) as response:
            return isinstance(json.load(response), dict)
    except (OSError, ValueError, urllib.error.URLError):
        return False


def _record_path(port: int) -> Path:
    return Path(tempfile.gettempdir()) / f"ffxiv-ccg-tensorboard-{port}.json"


def _pid_is_alive(pid: object) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _check_existing_service(port: int, log_dir: Path) -> bool:
    if not _is_ready(port):
        return False
    metadata = _read_record(port)
    if metadata is None or not _pid_is_alive(metadata.get("pid")):
        raise RuntimeError(
            f"端口 {port} 已有 TensorBoard，但无法确认它的事件目录；"
            "请关闭旧服务或修改 .env 的 TENSORBOARD_PORT。"
        )
    existing_dir = metadata.get("log_dir")
    if existing_dir != str(log_dir.resolve()):
        raise RuntimeError(
            f"端口 {port} 的 TensorBoard 正在读取 {existing_dir}，"
            f"当前模型需要 {log_dir.resolve()}；请关闭旧服务或修改 TENSORBOARD_PORT。"
        )
    return True


def _write_record(port: int, log_dir: Path, pid: int) -> None:
    atomic_write_json(_record_path(port), {"pid": pid, "log_dir": str(log_dir.resolve())})


def _read_record(port: int) -> dict[str, object] | None:
    try:
        metadata = json.loads(_record_path(port).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return metadata if isinstance(metadata, dict) else None


def _stop(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if process.stdin is not None:
        process.stdin.close()
    else:
        process.terminate()
    try:
        process.wait(timeout=7)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _run_owned_worker(port: int, log_dir: Path) -> int:
    """训练入口正常关闭或意外退出都会关闭管道，监控进程负责回收网页服务。"""
    child = subprocess.Popen(_command(port, log_dir), cwd=PROJECT_ROOT, stdin=subprocess.DEVNULL)
    try:
        while child.poll() is None:
            if select.select([sys.stdin], [], [], 0.25)[0]:
                return 0
        return child.returncode
    finally:
        _stop(child)
        metadata = _read_record(port)
        if metadata and metadata.get("pid") == os.getpid():
            _record_path(port).unlink(missing_ok=True)


def _start_background(*, port: int, log_dir: Path, owned: bool = False) -> subprocess.Popen | None:
    if _check_existing_service(port, log_dir):
        if owned:
            raise RuntimeError(f"端口 {port} 已有其他入口启动的 TensorBoard")
        print(f"TensorBoard 已在 http://127.0.0.1:{port} 运行。", flush=True)
        return None

    command = (
        [sys.executable, "-m", "ccg_tensorboard.server", "--port", str(port), "--logdir", str(log_dir)]
        if owned else _command(port, log_dir)
    )
    descriptor, log_name = tempfile.mkstemp(prefix="ffxiv-ccg-tensorboard-", suffix=".log")
    log_path = Path(log_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as log_file:
            process = subprocess.Popen(
                command,
                cwd=PROJECT_ROOT,
                stdin=subprocess.PIPE if owned else subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
    except OSError:
        log_path.unlink(missing_ok=True)
        raise

    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            ready = _is_ready(port)
            if process.poll() is not None:
                detail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                raise RuntimeError(f"TensorBoard 启动失败（日志：{log_path}）：\n{detail}")
            if ready:
                _write_record(port, log_dir, process.pid)
                print(f"TensorBoard 已就绪：http://127.0.0.1:{port}", flush=True)
                return process
            time.sleep(0.25)
        raise RuntimeError(f"TensorBoard 启动超时；请查看日志：{log_path}")
    except BaseException:
        _stop(process)
        raise


def _command(port: int, log_dir: Path) -> list[str]:
    return [
        sys.executable, "-m", "tensorboard.main", "--logdir", str(log_dir),
        "--host", "127.0.0.1", "--port", str(port),
    ]


def _settings(
    *,
    config: Path | None = None,
    logdir: Path | None = None,
    if_enabled: bool = False,
    scope: str = "bc",
) -> tuple[int, Path] | None:
    port = resolve_tensorboard_port(project_root=PROJECT_ROOT)
    config_path = resolve_policy_model_config_path(config)
    if scope == "bc":
        from training.config import load_run_config

        run_config = load_run_config(config_path)
    else:
        from grpo.config import load_grpo_config, load_grpo_run_config

        run_config = load_grpo_run_config(config_path)
    if if_enabled:
        settings = run_config.tensorboard if scope == "bc" else load_grpo_config(config_path).tensorboard
        if not settings.enabled:
            print(f"当前模型未启用 {scope.upper()} TensorBoard，跳过 Web 监控。", flush=True)
            return None

    log_dir = (
        resolve_project_path(logdir, project_root=PROJECT_ROOT)
        if logdir is not None
        else resolve_tensorboard_root(run_config.output_dir, resolve_policy_model_variant(config_path))
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"TensorBoard 网页 http://127.0.0.1:{port}", flush=True)
    print(f"事件目录 {log_dir}", flush=True)
    return port, log_dir


def start(
    *,
    config: Path | None = None,
    logdir: Path | None = None,
    background: bool = False,
    open_browser: bool = False,
    if_enabled: bool = False,
    scope: str = "bc",
) -> int:
    settings = _settings(config=config, logdir=logdir, if_enabled=if_enabled, scope=scope)
    if settings is None:
        return 0
    port, log_dir = settings
    if not background:
        return subprocess.call(_command(port, log_dir), cwd=PROJECT_ROOT)
    _start_background(port=port, log_dir=log_dir)
    if open_browser:
        webbrowser.open(f"http://127.0.0.1:{port}")
    return 0


@contextmanager
def training_monitor(scope: str):
    """监控不可用时允许训练继续，退出时只回收本次启动的服务。"""
    worker = None
    try:
        try:
            settings = _settings(scope=scope, if_enabled=True)
            if settings is not None:
                port, log_dir = settings
                worker = _start_background(port=port, log_dir=log_dir, owned=True)
                webbrowser.open(f"http://127.0.0.1:{port}")
        except Exception as error:  # noqa: BLE001 -- 监控配置和服务启动失败都不阻断训练
            print(f"TensorBoard Web 监控启动失败，训练仍会继续。{error}", file=sys.stderr)
        yield
    finally:
        if worker is not None:
            try:
                _stop(worker)
            except OSError as error:
                print(f"TensorBoard Web 监控关闭失败：{error}", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="托管训练入口启动的 TensorBoard 子进程")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--logdir", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(_run_owned_worker(args.port, args.logdir))
