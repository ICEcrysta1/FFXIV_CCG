"""ONNX 部署的 Tensor 类型与一致性门槛。"""

from __future__ import annotations

from dataclasses import dataclass

from ccg_contracts.precision import PRECISION_BF16, PRECISION_FLOAT16, PRECISION_FLOAT32
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.precision import model_dtype


@dataclass(frozen=True)
class PrecisionSpec:
    tensor_proto_name: str
    rtol: float
    atol: float

    @property
    def onnx_dtype(self) -> str:
        return f"tensor({self.tensor_proto_name.lower()})"


_PRECISION_SPECS = {
    # BF16 容差覆盖长历史的后端舍入差异，动作排名与选择另行校验。
    model_dtype(PRECISION_BF16): PrecisionSpec("BFLOAT16", rtol=2.5e-1, atol=2.5e-1),
    model_dtype(PRECISION_FLOAT32): PrecisionSpec("FLOAT", rtol=1e-5, atol=1e-5),
    model_dtype(PRECISION_FLOAT16): PrecisionSpec("FLOAT16", rtol=5e-3, atol=5e-3),
}
_ONNX_TORCH_DTYPES = {
    **{spec.onnx_dtype: dtype for dtype, spec in _PRECISION_SPECS.items()},
    "tensor(bool)": torch.bool,
    "tensor(int64)": torch.int64,
}


def validate_deployment_logit_softcap(softcap: float, *, precision: str) -> None:
    """已由 ModelConfig 校验的尺度，还须适合部署输出的数值范围。"""
    dtype = model_dtype(precision)
    if dtype == torch.float16:
        limits = torch.finfo(dtype)
        # FP16 的下界避开各后端对次正规数处理的差异，上界保证饱和值仍然有限。
        if not limits.tiny <= softcap <= limits.max:
            raise ValueError(
                "deployment float16 model.logit_softcap must be within the FP16 normal range "
                f"[{limits.tiny}, {limits.max}], got {softcap}"
            )


def precision_onnx_dtype(precision: str) -> str:
    """返回 ORT session 元数据使用的 Tensor 类型名。"""
    return _PRECISION_SPECS[model_dtype(precision)].onnx_dtype


def precision_onnx_data_type(precision: str, tensor_proto) -> int:
    """使用调用方加载的 ``onnx.TensorProto`` 返回正式枚举值。"""
    spec = _PRECISION_SPECS[model_dtype(precision)]
    return int(getattr(tensor_proto, spec.tensor_proto_name))


def onnx_torch_dtype(onnx_dtype: str) -> torch.dtype:
    """把 manifest/ORT Tensor 类型映射回 PyTorch dtype。"""
    try:
        return _ONNX_TORCH_DTYPES[onnx_dtype]
    except KeyError as exc:
        raise ValueError(f"unsupported ONNX tensor dtype: {onnx_dtype!r}") from exc


def precision_tolerances(dtype: torch.dtype) -> tuple[float, float]:
    """返回逐层/最终 logits 的相对和绝对一致性门槛。"""
    try:
        spec = _PRECISION_SPECS[dtype]
    except KeyError as exc:
        raise ValueError(f"unsupported deployment dtype: {dtype}") from exc
    return spec.rtol, spec.atol


def parity_max_abs_tolerance(precision: str) -> float:
    """返回回放 raw logits 的最大绝对误差门槛。"""
    return _PRECISION_SPECS[model_dtype(precision)].atol
