"""ONNX Runtime 执行提供程序与会话配置测试。"""

from __future__ import annotations

import pytest
from ccg_models_export.runtime.ort_runtime import (
    ORT_DISABLE_CPU_FALLBACK_KEY,
    create_ort_session,
    ort_session_options,
    ort_session_providers,
    resolve_ort_providers,
)


@pytest.mark.parametrize(
    ("available", "expected"),
    [
        (
            ("CUDAExecutionProvider", "CPUExecutionProvider"),
            ("CUDAExecutionProvider", "CPUExecutionProvider"),
        ),
        (("CPUExecutionProvider",), ("CPUExecutionProvider",)),
    ],
)
def test_ort_auto_provider_prefers_cuda_and_falls_back_to_cpu(available, expected):
    class FakeOrt:
        @staticmethod
        def get_available_providers():
            return available

    assert resolve_ort_providers(FakeOrt, "auto") == expected


def test_explicit_ort_provider_must_be_available():
    class FakeOrt:
        @staticmethod
        def get_available_providers():
            return ("CPUExecutionProvider",)

    with pytest.raises(RuntimeError, match="unavailable"):
        resolve_ort_providers(FakeOrt, "CUDAExecutionProvider")


def test_explicit_ort_provider_has_no_silent_fallback():
    class FakeOrt:
        @staticmethod
        def get_available_providers():
            return ("CUDAExecutionProvider", "CPUExecutionProvider")

    assert resolve_ort_providers(FakeOrt, "CUDAExecutionProvider") == (
        "CUDAExecutionProvider",
    )


def test_cuda_session_provider_disables_tf32_for_fp32_parity():
    assert ort_session_providers(
        ("CUDAExecutionProvider", "CPUExecutionProvider")
    ) == [
        ("CUDAExecutionProvider", {"use_tf32": "0"}),
        "CPUExecutionProvider",
    ]


def test_explicit_provider_disables_ort_cpu_fallback():
    class FakeSessionOptions:
        def __init__(self):
            self.entries = {}

        def add_session_config_entry(self, key, value):
            self.entries[key] = value

    class FakeOrt:
        SessionOptions = FakeSessionOptions

    explicit = ort_session_options(FakeOrt, "CUDAExecutionProvider")
    cpu = ort_session_options(FakeOrt, "CPUExecutionProvider")
    automatic = ort_session_options(FakeOrt, "auto")

    assert explicit.entries == {ORT_DISABLE_CPU_FALLBACK_KEY: "1"}
    assert cpu.entries == {}
    assert automatic.entries == {}


def test_ort_session_failure_reports_dependency_reinstall(tmp_path):
    class FakeSessionOptions:
        def add_session_config_entry(self, _key, _value):
            return None

    class FakeOrt:
        __version__ = "99.0"
        SessionOptions = FakeSessionOptions

        @staticmethod
        def get_available_providers():
            return ("CUDAExecutionProvider",)

        @staticmethod
        def InferenceSession(*_args, **_kwargs):
            raise OSError("missing CUDA DLL")

    with pytest.raises(RuntimeError, match="uv sync --locked --reinstall-package onnxruntime-gpu"):
        create_ort_session(
            FakeOrt,
            tmp_path / "model.onnx",
            "CUDAExecutionProvider",
        )
