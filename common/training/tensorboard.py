"""跨 BC 与 GRPO 训练流程共用的 TensorBoard 写入工具。"""

from __future__ import annotations

import atexit
import math
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path

from ccg_config.tensorboard import TensorBoardConfig, resolve_tensorboard_root

from .tensorboard_labels import tensorboard_tag

_ACTIVE_WRITER_CLOSE_CALLBACKS: dict[int, Callable[[], None]] = {}


def _resolve_summary_writer():
    """延迟导入可选依赖，使未启用 TensorBoard 的路径不受影响。"""
    from torch.utils.tensorboard import SummaryWriter

    return SummaryWriter


def create_tensorboard_writer(
    config: TensorBoardConfig,
    output_dir: Path,
    *,
    run_name: str,
    model_variant: str | None = None,
):
    """为一次训练创建独立事件目录；禁用时不导入 TensorBoard。"""
    if not config.enabled:
        return None

    root = resolve_tensorboard_root(output_dir, model_variant)

    try:
        summary_writer = _resolve_summary_writer()
    except ImportError as exc:
        raise RuntimeError(
            "TensorBoard is enabled but its dependency is missing. Run `uv sync --locked`."
        ) from exc

    root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f")
    base_name = f"{run_name}-{timestamp}"
    log_dir = root / base_name
    suffix = 1
    while log_dir.exists():
        log_dir = root / f"{base_name}-{suffix:03d}"
        suffix += 1
    writer = summary_writer(log_dir=str(log_dir), flush_secs=config.flush_secs)

    def close_at_exit() -> None:
        _ACTIVE_WRITER_CLOSE_CALLBACKS.pop(id(writer), None)
        writer.close()

    _ACTIVE_WRITER_CLOSE_CALLBACKS[id(writer)] = close_at_exit
    atexit.register(close_at_exit)
    return writer


def write_scalar_metrics(
    writer,
    metrics: Mapping[str, object],
    *,
    prefix: str,
    global_step: int,
) -> None:
    """写入有限数值型指标，忽略非数值和 NaN/Inf。"""
    if writer is None:
        return
    for name, value in metrics.items():
        try:
            if hasattr(value, "detach"):
                value = value.detach()
            if hasattr(value, "item"):
                value = value.item()
            scalar = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(scalar):
            writer.add_scalar(tensorboard_tag(f"{prefix}/{name}"), scalar, global_step)


def close_tensorboard_writer(writer) -> None:
    """关闭并刷新 SummaryWriter。"""
    if writer is not None:
        callback = _ACTIVE_WRITER_CLOSE_CALLBACKS.pop(id(writer), None)
        if callback is not None:
            atexit.unregister(callback)
        writer.close()


__all__ = [
    "close_tensorboard_writer",
    "create_tensorboard_writer",
    "write_scalar_metrics",
]
