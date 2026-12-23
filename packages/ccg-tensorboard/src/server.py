"""启动读取项目根目录 `.env` 端口设置的 TensorBoard 本地网页。"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import webbrowser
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


def _write_record(
    port: int,
    log_dir: Path,
    pid: int,
    *,
    owner_pid: int | None = None,
    spawner_pid: int | None = None,
    ready: bool = True,
) -> None:
    metadata = {"pid": pid, "log_dir": str(log_dir.resolve())}
    if owner_pid is not None:
        metadata.update(owner_pid=owner_pid, spawner_pid=spawner_pid, ready=ready)
    atomic_write_json(_record_path(port), metadata)


def _read_record(port: int) -> dict[str, object] | None:
    try:
        metadata = json.loads(_record_path(port).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return metadata if isinstance(metadata, dict) else None


def _stop_path(port: int, pid: int) -> Path:
    return Path(tempfile.gettempdir()) / f"ffxiv-ccg-tensorboard-{port}-{pid}.stop"


def stop_owned(owner_pid: int) -> None:
    """仅请求关闭属于当前训练入口的后台服务。"""
    port = resolve_tensorboard_port(project_root=PROJECT_ROOT)
    metadata = _read_record(port)
    if metadata is None or metadata.get("owner_pid") != owner_pid:
        return
    pid = metadata.get("pid")
    if not _pid_is_alive(pid):
        _record_path(port).unlink(missing_ok=True)
        return
    _stop_path(port, pid).touch()
    deadline = time.monotonic() + 5
    while _pid_is_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    if _pid_is_alive(pid):
        raise RuntimeError(f"TensorBoard 关闭超时：pid={pid}")


def _run_owned_worker(
    command: list[str], *, port: int, log_dir: Path, owner_pid: int, spawner_pid: int
) -> int:
    """Web 进程由本 worker 持有；入口退出或发出停止请求时清理它。"""
    if not _pid_is_alive(owner_pid):
        return 0
    child = subprocess.Popen(
        command,
        cwd=PROJECT_ROOT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    stop_file = _stop_path(port, os.getpid())
    try:
        _write_record(
            port, log_dir, os.getpid(),
            owner_pid=owner_pid, spawner_pid=spawner_pid, ready=False,
        )
        while child.poll() is None:
            metadata = _read_record(port)
            ready = bool(
                metadata
                and metadata.get("pid") == os.getpid()
                and metadata.get("ready")
            )
            if (
                stop_file.exists()
                or not _pid_is_alive(owner_pid)
                or (not ready and not _pid_is_alive(spawner_pid))
            ):
                child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                return 0
            time.sleep(0.25)
        return child.returncode
    finally:
        metadata = _read_record(port)
        if metadata and metadata.get("pid") == os.getpid():
            _record_path(port).unlink(missing_ok=True)
        stop_file.unlink(missing_ok=True)


def _start_owned_background(*, port: int, log_dir: Path, owner_pid: int) -> None:
    if _check_existing_service(port, log_dir):
        metadata = _read_record(port)
        if (
            metadata
            and metadata.get("owner_pid") == owner_pid
            and metadata.get("ready")
        ):
            print(f"TensorBoard 已在 http://127.0.0.1:{port} 运行。", flush=True)
            return
        raise RuntimeError(
            f"端口 {port} 上的 TensorBoard 不属于当前训练入口；"
            "请先关闭旧服务或修改 TENSORBOARD_PORT。"
        )

    descriptor, log_name = tempfile.mkstemp(
        prefix="ffxiv-ccg-tensorboard-", suffix=".log"
    )
    log_path = Path(log_name)
    worker_command = [
        sys.executable,
        "-m",
        "ccg_tensorboard.server",
        "--owner-pid",
        str(owner_pid),
        "--spawner-pid",
        str(os.getpid()),
        "--port",
        str(port),
        "--logdir",
        str(log_dir),
    ]
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as log_file:
            subprocess.Popen(
                worker_command,
                cwd=PROJECT_ROOT,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
    except Exception:
        log_path.unlink(missing_ok=True)
        raise

    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            metadata = _read_record(port)
            if metadata and metadata.get("spawner_pid") == os.getpid():
                worker_pid = metadata.get("pid")
            else:
                worker_pid = None
            if worker_pid is not None and not _pid_is_alive(worker_pid):
                detail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                raise RuntimeError(
                    f"TensorBoard 启动失败（日志：{log_path}）：\n{detail}"
                )
            if worker_pid is not None and _is_ready(port):
                _write_record(
                    port,
                    log_dir,
                    worker_pid,
                    owner_pid=owner_pid,
                    spawner_pid=os.getpid(),
                    ready=True,
                )
                print(f"TensorBoard 已就绪：http://127.0.0.1:{port}", flush=True)
                return
            time.sleep(0.25)
        raise RuntimeError(f"TensorBoard 启动超时；请查看日志：{log_path}")
    except BaseException:
        metadata = _read_record(port)
        if metadata and metadata.get("spawner_pid") == os.getpid():
            _stop_path(port, metadata["pid"]).touch()
        raise


def _start_background(
    command: list[str], *, port: int, log_dir: Path, owner_pid: int | None = None
) -> None:
    """启动后台服务并等待就绪，失败时保留日志供排查。"""
    if owner_pid is not None:
        _start_owned_background(port=port, log_dir=log_dir, owner_pid=owner_pid)
        return
    if _check_existing_service(port, log_dir):
        print(f"TensorBoard 已在 http://127.0.0.1:{port} 运行。", flush=True)
        return

    descriptor, log_name = tempfile.mkstemp(
        prefix="ffxiv-ccg-tensorboard-", suffix=".log"
    )
    log_path = Path(log_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as log_file:
            process = subprocess.Popen(
                command,
                cwd=PROJECT_ROOT,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
    except Exception:
        log_path.unlink(missing_ok=True)
        raise

    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if _is_ready(port):
            if process.poll() is not None:
                _check_existing_service(port, log_dir)
                raise RuntimeError(f"TensorBoard 进程已退出；请查看日志：{log_path}")
            try:
                _write_record(port, log_dir, process.pid)
            except Exception:
                process.terminate()
                raise
            print(f"TensorBoard 已就绪：http://127.0.0.1:{port}", flush=True)
            return
        if process.poll() is not None:
            detail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            raise RuntimeError(f"TensorBoard 启动失败（日志：{log_path}）：\n{detail}")
        time.sleep(0.25)
    process.terminate()
    raise RuntimeError(f"TensorBoard 启动超时；请查看日志：{log_path}")


def _command(port: int, log_dir: Path) -> list[str]:
    return [
        sys.executable, "-m", "tensorboard.main", "--logdir", str(log_dir),
        "--host", "127.0.0.1", "--port", str(port),
    ]


def start(
    *,
    config: Path | None = None,
    logdir: Path | None = None,
    background: bool = False,
    open_browser: bool = False,
    if_enabled: bool = False,
    scope: str = "bc",
    owner_pid: int | None = None,
) -> int:
    """按所选模型配置启动 TensorBoard，网页仅监听本机回环地址。"""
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
            return 0

    log_dir = (
        resolve_project_path(logdir, project_root=PROJECT_ROOT)
        if logdir is not None
        else resolve_tensorboard_root(run_config.output_dir, resolve_policy_model_variant(config_path))
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    command = _command(port, log_dir)
    print(f"TensorBoard 网页 http://127.0.0.1:{port}", flush=True)
    print(f"事件目录 {log_dir}", flush=True)
    if background:
        _start_background(command, port=port, log_dir=log_dir, owner_pid=owner_pid)
        if open_browser:
            webbrowser.open(f"http://127.0.0.1:{port}")
        return 0
    return subprocess.call(command, cwd=PROJECT_ROOT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="托管训练入口启动的 TensorBoard 子进程")
    parser.add_argument("--owner-pid", type=int, required=True)
    parser.add_argument("--spawner-pid", type=int, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--logdir", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(_run_owned_worker(
        _command(args.port, args.logdir),
        port=args.port, log_dir=args.logdir,
        owner_pid=args.owner_pid, spawner_pid=args.spawner_pid,
    ))
