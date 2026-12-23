"""按导出时的 ONNX Runtime 版本记录部署目标。"""

from __future__ import annotations

from ccg_config.onnx import ORT_PROVIDER_CUDA
from ccg_contracts.precision import PRECISION_BF16


def runtime_targets(
    *,
    precision: str,
    ort_version: str,
    provider: str,
) -> dict[str, object]:
    """生成 Python 和 .NET 部署目标。"""
    bf16 = precision == PRECISION_BF16
    if bf16 and provider != ORT_PROVIDER_CUDA:
        raise RuntimeError("BF16 runtime target requires CUDAExecutionProvider")
    return {
        "execution_provider": provider,
        "python": {
            "package": "onnxruntime-gpu" if bf16 else "onnxruntime",
            "version": ort_version,
        },
        "dotnet": {
            "package": "Microsoft.ML.OnnxRuntime.Gpu" if bf16 else "Microsoft.ML.OnnxRuntime",
            "version": ort_version,
        },
    }
