"""验证 Benchmark 复用训练终端的单行显示。"""

from io import StringIO
from types import SimpleNamespace

import pytest
from ccg_training.bc import progress


def test_benchmark_redirected_progress_writes_one_final_score(monkeypatch):
    stream = StringIO()
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(progress.sys, "stderr", stream)
    monkeypatch.setattr(progress, "time", SimpleNamespace(monotonic=lambda: clock.now))

    with progress.BenchmarkProgress(epoch=2, max_epochs=3) as display:
        display.update(0, 3)
        clock.now = 102.0
        display.update(1, 3)
        clock.now = 106.0
        display.update(3, 3)
        display.finish(556.249)

    header, result = stream.getvalue().splitlines()
    assert header.split() == ["Val", "PPCD"]
    assert result.startswith("     2/3   556.25: 100% ")
    assert result.endswith("3/3 2.0s/scene 6.0s<0.0s")


def test_benchmark_tty_updates_in_place_and_publishes_score_with_completion(monkeypatch):
    class Terminal(StringIO):
        def isatty(self):
            return True

    stream = Terminal()
    clock = SimpleNamespace(now=1.0)
    monkeypatch.setattr(progress.sys, "stderr", stream)
    monkeypatch.setattr(progress, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(progress, "_terminal_width", lambda _stream: 79)

    with progress.BenchmarkProgress(epoch=1, max_epochs=1) as display:
        display.update(0, 2)
        clock.now = 2.0
        display.update(1, 2)
        clock.now = 3.0
        display.update(2, 2)
        display.finish(550.0)

    header, updates, end = stream.getvalue().split("\n")
    blank, initial, halfway, result = updates.split("\r")
    assert header.split() == ["Val", "PPCD"]
    assert not blank and not end
    assert "  0%" in initial
    assert " 50%" in halfway
    assert "550.00: 100%" in result
    assert all(row.endswith("\x1b[K") and len(row.removesuffix("\x1b[K")) <= 79 for row in (initial, halfway, result))


def test_benchmark_failure_closes_partial_progress_line(monkeypatch):
    stream = StringIO()
    monkeypatch.setattr(progress.sys, "stderr", stream)

    with pytest.raises(RuntimeError, match="场景失败"), progress.BenchmarkProgress(epoch=1, max_epochs=1) as display:
        display.update(0, 3)
        display.update(1, 3)
        raise RuntimeError("场景失败")

    header, result = stream.getvalue().splitlines()
    assert header.split() == ["Val", "PPCD"]
    assert "-:  33%" in result
    assert "1/3" in result
