"""ONNX 导出报告归并与 golden 文件可复现性测试。"""

from __future__ import annotations

import numpy as np
from ccg_models_export.io.artifact_io import (
    normalize_torch_reports,
    write_deterministic_npz,
)


def test_golden_npz_is_byte_reproducible(tmp_path):
    arrays = {"b": np.array([2.0]), "a": np.array([1], dtype=np.int64)}
    first = tmp_path / "first.npz"
    second = tmp_path / "second.npz"

    write_deterministic_npz(first, arrays)
    write_deterministic_npz(second, arrays)

    assert first.read_bytes() == second.read_bytes()


def test_multiple_torch_reports_are_combined(tmp_path):
    (tmp_path / "onnx_export_a.md").write_text("first", encoding="utf-8")
    (tmp_path / "onnx_export_b.md").write_text("second", encoding="utf-8")

    normalize_torch_reports(tmp_path)

    report = (tmp_path / "torch_export_report.md").read_text(encoding="utf-8")
    assert "onnx_export_a.md" in report
    assert "first" in report
    assert "onnx_export_b.md" in report
    assert "second" in report
    assert not list(tmp_path.glob("onnx_export_*.md"))
