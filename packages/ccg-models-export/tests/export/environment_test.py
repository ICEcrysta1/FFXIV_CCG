"""低精度导出的设备与执行提供程序校验测试。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from ccg_kernels.pytorch.backend import torch
from ccg_models_export.config import OnnxExportConfig
from ccg_models_export.export import environment as environment_module
from ccg_models_export.export.api import export_package


@pytest.mark.parametrize(("precision", "provider", "devices", "message"), [
    ("float16", "CPUExecutionProvider", ("cpu",), "float16.*non-CPU"),
    ("bf16", "auto", ("cuda",), "bf16.*explicit CUDAExecutionProvider"),
])
def test_low_precision_export_rejects_unsupported_provider(tmp_path, precision, provider, devices, message):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"not-read")

    with pytest.raises(ValueError, match=message):
        export_package(OnnxExportConfig(
            checkpoint_path=checkpoint,
            output_dir=tmp_path / "deployment",
            deployment_profile_path=None,
            opset=18,
            precision=precision,
            ort_provider=provider,
            validation_devices=devices,
            overwrite=False,
        ))


def test_bf16_export_checks_device_and_provider_without_version_pins(monkeypatch):
    dependencies = (object(), SimpleNamespace(get_available_providers=lambda: ["CUDAExecutionProvider"]), object())
    monkeypatch.setattr(environment_module, "import_onnx_dependencies", lambda: dependencies)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)

    assert environment_module.validate_export_environment(
        precision="bf16", ort_provider="CUDAExecutionProvider", validation_devices=("cuda",),
    ) == dependencies
