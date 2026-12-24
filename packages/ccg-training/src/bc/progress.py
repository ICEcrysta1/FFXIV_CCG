"""按累计指标自动生成单轮训练与验证的进度表。"""

from __future__ import annotations

import os
import shutil
import sys
import time
from collections import deque
from collections.abc import Mapping
from copy import copy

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


def format_metrics(metrics: Mapping[str, float], *, epoch: str) -> str:
    """回放按场景分行，避免重复打印已在验证进度中显示的分类指标。"""
    labels = ("Val", "scene", "PPS", "norm", "fights", "seconds", "GCD", "direct", "DoT", "score")
    widths = (max(8, len(epoch)), 6, 8, 8, 6, 9, 6, 11, 9, 8)
    rows = [_columns(labels, widths)]
    for scene in ("val", "none"):
        prefix = f"{scene}_pps"
        values = [epoch, scene]
        for suffix, precision in (
            ("", ".2f"), ("_normalized", ".4f"), ("_fights", ".0f"), ("_duration_seconds", ".2f"),
            ("_output_gcds", ".0f"), ("_cumulative_potency", ".1f"), ("_cumulative_dot_potency", ".1f"),
        ):
            value = metrics.get(prefix + suffix)
            values.append(format(value, precision) if value is not None else "-")
        values.append(f"{metrics['top1_val_pps_average']:.4f}" if scene == "val" else "-")
        rows.append(_columns(values, widths))
    return "\n".join(rows)


class EpochProgress:
    """交互终端定时读取指标；重定向时只输出表头和最终结果。"""

    def __init__(
        self,
        totals: MetricAccumulator,
        device,
        *,
        epoch: int,
        max_epochs: int | None,
        phase: str,
        total: int,
    ):
        self.totals, self.device, self.total = totals, device, total
        self.epoch = f"{epoch}/{max_epochs}" if max_epochs is not None else str(epoch)
        self.labels = (phase, "GPU_mem", *(_label(name) for name in totals.display_names))
        self.widths = tuple(max(8, len(label)) for label in self.labels)
        self.widths = (max(self.widths[0], len(self.epoch)), *self.widths[1:])
        self.stream = sys.stderr
        self.interactive = self.stream.isatty()
        self.n = 0

    def _terminal_width(self) -> int:
        try:
            columns = os.get_terminal_size(self.stream.fileno()).columns
        except (AttributeError, OSError, ValueError):
            columns = shutil.get_terminal_size(fallback=(120, 20)).columns
        return (columns or 120) - 1

    def __enter__(self):
        self.snapshot = self.pending = None
        if self.interactive and self.device.type == "cuda":
            self.snapshot = copy(self.totals)
            self.snapshot.totals = torch.empty_like(self.totals.totals, device="cpu", pin_memory=True)
            self.snapshot.counts = None
            self.ready = torch.cuda.Event()
        self.started = self.last_display = time.monotonic()
        self.rate_samples = deque([(self.started, 0)])
        header = _columns(self.labels, self.widths)
        self.display_width = self._terminal_width() if self.interactive else 0
        suffix = self._progress_suffix(0.0, len(header))
        column_width = max(0, self.display_width - len(suffix)) if self.interactive else len(header)
        self.stream.write(header[:column_width] + "\n")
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
        if self.totals.counts is not None and any(
            name in self.totals.display_names for name in self.totals.count_names
        ):
            if self.snapshot.counts is None:
                self.snapshot.count_names = self.totals.count_names
                self.snapshot.counts = torch.empty_like(self.totals.counts, device="cpu", pin_memory=True)
            self.snapshot.counts.copy_(self.totals.counts, non_blocking=True)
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

    def _progress_suffix(
        self, elapsed: float, column_width: int, n: int = 0, rate: float = 0.0, decisions: int = 0,
    ) -> str:
        speed = f"{1 / rate:.1f}s/it" if 0 < rate < 1 else f"{rate:.1f}it/s"
        decisions_per_second = decisions / elapsed if elapsed else 0.0
        fraction = min(1.0, n / self.total) if self.total else 0.0
        remaining = (self.total - n) / rate if rate and n < self.total else 0.0
        prefix = f": {int(fraction * 100):3d}% "
        # 进度行按字符数分配列宽，单位保持单列字符，避免双宽汉字触发折行。
        tail = f" {n}/{self.total} {speed} {decisions_per_second:.0f}dec/s {elapsed:.1f}s<{remaining:.1f}s"
        bar_width = (
            min(12, max(1, self.display_width - column_width - len(prefix) - len(tail)))
            if self.interactive else 12
        )
        filled = int(fraction * bar_width)
        bar = "━" * filled + "─" * (bar_width - filled)
        return prefix + bar + tail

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
            *(f"{metrics[name]:.4g}" if name in metrics else "-" for name in self.totals.display_names),
        ), self.widths)
        if snapshot is None:
            now = time.monotonic()
            n, rate = self.n, self._rate(now)
        else:
            n, now, rate = snapshot
        if self.interactive:
            self.display_width = self._terminal_width()
        suffix = self._progress_suffix(max(0.0, now - self.started), len(columns), n, rate, totals.weight)
        if self.interactive:
            columns = columns[:max(0, self.display_width - len(suffix))]
            line = "\r" + (columns + suffix)[:self.display_width] + "\x1b[K"
        else:
            line = columns + suffix
        self.stream.write(line + ("\n" if final else ""))
        if final and not interrupted:
            # 分组结果只在轮末另起一行，窄终端仍能看到实时训练速度。
            details = "  ".join(
                f"{_label(name)} {metrics[name]:.2%}" if name in metrics else f"{_label(name)} -"
                for name in totals.count_names if name not in totals.display_names
            )
            if details:
                self.stream.write(f"{self.labels[0]:>8} {self.epoch:>8}  {details}\n")
        self.stream.flush()
        self.last_display = now

    def __exit__(self, exc_type, exc_value, traceback):
        self._display(final=True, interrupted=exc_type is not None)


__all__ = ["EpochProgress", "format_metrics"]
