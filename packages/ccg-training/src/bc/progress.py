"""终端中的逐轮训练和 Benchmark 进度。"""

from __future__ import annotations

import os
import shutil
import sys
import time
from collections import deque
from copy import copy
from typing import Self

from ccg_kernels.pytorch.backend import torch

from ..metrics import MetricAccumulator

_LABELS = {
    "cross_entropy_loss": "ce",
    "value_preference_loss": "value_aux",
    "mtp_loss": "mtp",
    "mtp_weight": "mtp_w",
    "top1_accuracy": "top1",
    "top3_accuracy": "top3",
    "gcd_top1_accuracy": "GCD@1",
    "ogcd_top1_accuracy": "oGCD@1",
}


def _label(name: str) -> str:
    if name.startswith("mtp_") and name.endswith("_accuracy"):
        _, depth, rank, _ = name.split("_")
        return f"MTP-{depth}@{rank.removeprefix('top')}"
    return _LABELS.get(name, name)


def _columns(values, widths) -> str:
    return " ".join(f"{value:>{width}}" for width, value in zip(widths, values))


def _terminal_width(stream) -> int:
    try:
        columns = os.get_terminal_size(stream.fileno()).columns
    except (AttributeError, OSError, ValueError):
        columns = shutil.get_terminal_size(fallback=(120, 20)).columns
    return (columns or 120) - 1


def _progress_suffix(
    n: int, total: int, elapsed: float, rate: float, *,
    unit: str, detail: str = "", terminal_width: int | None, columns_width: int,
) -> str:
    speed = f"{1 / rate:.1f}s/{unit}" if 0 < rate < 1 else f"{rate:.1f}{unit}/s"
    fraction = min(1.0, n / total) if total else 0.0
    remaining = (total - n) / rate if rate and n < total else 0.0
    prefix = f": {int(fraction * 100):3d}% "
    # 保持单列字符单位，避免窄终端折行。
    tail = f" {n}/{total} {speed}{detail} {elapsed:.1f}s<{remaining:.1f}s"
    bar_width = (
        min(12, max(1, terminal_width - columns_width - len(prefix) - len(tail)))
        if terminal_width is not None else 12
    )
    filled = int(fraction * bar_width)
    return prefix + "━" * filled + "─" * (bar_width - filled) + tail


def _progress_line(columns: str, suffix: str, terminal_width: int | None) -> str:
    if terminal_width is None:
        return columns + suffix
    columns = columns[:max(0, terminal_width - len(suffix))]
    return "\r" + (columns + suffix)[:terminal_width] + "\x1b[K"


class EpochProgress:
    """交互终端定时读取指标；重定向时只输出表头和最终结果。"""

    def __init__(
        self,
        totals: MetricAccumulator,
        device,
        *,
        epoch: int,
        max_epochs: int | None,
        total: int,
    ):
        self.totals, self.device, self.total = totals, device, total
        self.epoch = f"{epoch}/{max_epochs}" if max_epochs is not None else str(epoch)
        self.labels = ("Epoch", "GPU_mem", *(_label(name) for name in totals.names))
        self.widths = tuple(max(8, len(label)) for label in self.labels)
        self.widths = (max(self.widths[0], len(self.epoch)), *self.widths[1:])
        self.stream = sys.stderr
        self.interactive = self.stream.isatty()
        self.n = 0

    def __enter__(self):
        self.snapshot = self.pending = None
        if self.interactive and self.device.type == "cuda":
            self.snapshot = copy(self.totals)
            self.snapshot.totals = torch.empty_like(self.totals.totals, device="cpu", pin_memory=True)
            self.snapshot.count_names = ()
            self.snapshot.counts = None
            self.ready = torch.cuda.Event()
        self.started = self.last_display = time.monotonic()
        self.rate_samples = deque([(self.started, 0)])
        header = _columns(self.labels, self.widths)
        display_width = _terminal_width(self.stream) if self.interactive else None
        if display_width is not None:
            suffix = _progress_suffix(
                0, self.total, 0.0, 0.0, unit="it", detail=" 0dec/s",
                terminal_width=display_width, columns_width=len(header),
            )
            header = header[:max(0, display_width - len(suffix))]
        self.stream.write(header + "\n")
        self.stream.flush()
        return self

    def update(self) -> None:
        self.n += 1
        now = time.monotonic()
        self.rate_samples.append((now, self.n))
        rate = self._rate(now)
        if not self.interactive:
            return
        if self.pending is not None:
            if self.ready.query():
                self._display(snapshot=self.pending)
                self.pending = None
            return
        if now - self.last_display < 0.2:
            return
        if self.snapshot is None:
            self._display()
            return
        # 同一流上先拷贝累计值再记录事件；直到拷贝完成才读或复用锁页内存。
        self.snapshot.totals.copy_(self.totals.totals, non_blocking=True)
        self.snapshot.weight = self.totals.weight
        self.ready.record(torch.cuda.current_stream(self.device))
        self.pending = self.n, now, rate

    def _rate(self, now: float) -> float:
        # 保留跨越窗口起点的锚点，非交互输出也持续更新近期速度。
        window_start = max(self.started, now - 5.0)
        while len(self.rate_samples) > 1 and self.rate_samples[1][0] <= window_start:
            self.rate_samples.popleft()
        first_time, first_count = self.rate_samples[0]
        if len(self.rate_samples) > 1 and first_time < window_start:
            next_time, next_count = self.rate_samples[1]
            # 按跨界批次的时间占比折算计数，避免长停顿继续污染整个恢复窗口。
            first_count += (next_count - first_count) * (window_start - first_time) / (next_time - first_time)
        window_elapsed = now - window_start
        return (self.n - first_count) / window_elapsed if window_elapsed else 0.0

    def _display(
        self, *, final: bool = False, interrupted: bool = False,
        snapshot: tuple[int, float, float] | None = None,
    ) -> None:
        # 结束时直接读取最终累计值；异常退出不等待设备，以免覆盖原始异常。
        totals = self.snapshot if snapshot is not None else self.totals
        metrics = {} if interrupted else totals.mean()
        memory = (
            f"{torch.cuda.memory_reserved(self.device) / 2**30:.3g}G"
            if self.device.type == "cuda" and not interrupted else "-"
        )
        columns = _columns((
            self.epoch, memory,
            *(f"{metrics[name]:.4g}" if name in metrics else "-" for name in self.totals.names),
        ), self.widths)
        if snapshot is None:
            now = time.monotonic()
            n, rate = self.n, self._rate(now)
        else:
            n, now, rate = snapshot
        display_width = _terminal_width(self.stream) if self.interactive else None
        elapsed = max(0.0, now - self.started)
        decisions_per_second = totals.weight / elapsed if elapsed else 0.0
        suffix = _progress_suffix(
            n, self.total, elapsed, rate, unit="it", detail=f" {decisions_per_second:.0f}dec/s",
            terminal_width=display_width, columns_width=len(columns),
        )
        line = _progress_line(columns, suffix, display_width)
        self.stream.write(line + ("\n" if final else ""))
        if final and not interrupted:
            # 分组结果只在轮末另起一行，窄终端仍能看到实时训练速度。
            details = "  ".join(
                f"{_label(name)} {metrics[name]:.2%}" if name in metrics else f"{_label(name)} -"
                for name in totals.count_names
            )
            if details:
                self.stream.write(f"{self.labels[0]:>8} {self.epoch:>8}  {details}\n")
        self.stream.flush()
        self.last_display = now

    def __exit__(self, exc_type, exc_value, traceback):
        self._display(final=True, interrupted=exc_type is not None)


class BenchmarkProgress:
    """展示每轮评估的场景完成数与最终综合 PPCD。"""

    def __init__(self, *, epoch: int, max_epochs: int):
        self.epoch = f"{epoch}/{max_epochs}"
        self.widths = (max(8, len(self.epoch)), 8)
        self.stream = sys.stderr
        self.interactive = self.stream.isatty()
        self.n = 0
        self.total: int | None = None
        self.ppcd: float | None = None

    def __enter__(self) -> Self:
        self.started = self.last_display = time.monotonic()
        return self

    def update(self, completed: int, total: int) -> None:
        first = self.total is None
        self.n, self.total = completed, total
        if first:
            self.stream.write(_columns(("Val", "PPCD"), self.widths) + "\n")
            self.stream.flush()
        now = time.monotonic()
        if self.interactive and completed < total and (first or now - self.last_display >= 0.2):
            self._display(now)

    def finish(self, ppcd: float) -> None:
        self.ppcd = ppcd

    def _display(self, now: float, *, final: bool = False) -> None:
        elapsed = max(0.0, now - self.started)
        rate = self.n / elapsed if elapsed else 0.0
        columns = _columns((self.epoch, f"{self.ppcd:.2f}" if self.ppcd is not None else "-"), self.widths)
        display_width = _terminal_width(self.stream) if self.interactive else None
        suffix = _progress_suffix(
            self.n, self.total or 0, elapsed, rate, unit="scene",
            terminal_width=display_width, columns_width=len(columns),
        )
        self.stream.write(_progress_line(columns, suffix, display_width) + ("\n" if final else ""))
        self.stream.flush()
        self.last_display = now

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if self.total is not None:
            self._display(time.monotonic(), final=True)


__all__ = ["BenchmarkProgress", "EpochProgress"]
