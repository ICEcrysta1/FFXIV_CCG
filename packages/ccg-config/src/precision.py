"""模型计算精度与缓存张量 dtype 的配置和解析。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .project import PROJECT_ROOT, load_yaml_mapping

if TYPE_CHECKING:
    import torch

PRECISION_CONFIG_PATH = PROJECT_ROOT / "config" / "precision.yaml"

# IEEE 754 单精度的正规数边界，读取配置时无需加载 PyTorch。
FP32_MIN_NORMAL = float.fromhex("0x1p-126")
FP32_MAX = float.fromhex("0x1.fffffep+127")

PRECISION_BF16 = "bf16"
PRECISION_FLOAT32 = "float32"
PRECISION_FLOAT16 = "float16"
_MODEL_DTYPES = {
    PRECISION_BF16: "bfloat16",
    PRECISION_FLOAT32: "float32",
    PRECISION_FLOAT16: "float16",
}
SUPPORTED_PRECISIONS = tuple(_MODEL_DTYPES)
_PRECISION_ALIASES = {"bfloat16": PRECISION_BF16, "fp32": PRECISION_FLOAT32, "fp16": PRECISION_FLOAT16}


def normalize_model_precision(value: object, *, field_name: str = "training.precision") -> str:
    """将 YAML 精度别名统一为模型和 checkpoint 使用的名称。"""
    name = str(value).strip().lower()
    name = _PRECISION_ALIASES.get(name, name)
    if name not in _MODEL_DTYPES:
        raise ValueError(f"{field_name} must be one of {', '.join(SUPPORTED_PRECISIONS)}, got {value!r}")
    return name


def _torch_dtype(name: str) -> torch.dtype:
    import torch

    return getattr(torch, name)


def model_dtype(precision: object, *, field_name: str = "precision") -> torch.dtype:
    """根据已规范化的模型精度解析参数和 autocast 使用的 dtype。"""
    if not isinstance(precision, str) or precision not in _MODEL_DTYPES:
        raise ValueError(f"unsupported {field_name}: {precision!r}")
    return _torch_dtype(_MODEL_DTYPES[precision])


def checkpoint_parameter_dtype(checkpoint: Mapping[str, object]) -> torch.dtype | None:
    """允许旧权重缺少参数精度，显式覆盖计算精度时仍需校验已保存的值。"""
    if "training_parameter_precision" not in checkpoint:
        return None
    return model_dtype(checkpoint["training_parameter_precision"], field_name="checkpoint training_parameter_precision")


@dataclass(frozen=True)
class PrecisionConfig:
    """缓存数值和算子索引独立指定张量类型。"""

    int_dtype: str
    index_dtype: str
    float_dtype: str

    def __post_init__(self) -> None:
        if self.int_dtype not in ("int32", "int64"):
            raise ValueError(f"precision.int_dtype must be int32 or int64, got {self.int_dtype!r}")
        # 交叉熵目标和 gather 索引要求 int64。
        if self.index_dtype != "int64":
            raise ValueError(f"precision.index_dtype must be int64, got {self.index_dtype!r}")
        precision = normalize_model_precision(self.float_dtype, field_name="precision.float_dtype")
        object.__setattr__(self, "float_dtype", _MODEL_DTYPES[precision])

    def resolve_int_dtype(self) -> torch.dtype:
        return _torch_dtype(self.int_dtype)

    def resolve_index_dtype(self) -> torch.dtype:
        return _torch_dtype(self.index_dtype)

    def resolve_float_dtype(self) -> torch.dtype:
        return _torch_dtype(self.float_dtype)


def load_precision_config(path: Path | None = None) -> PrecisionConfig:
    """读取缓存张量精度配置。"""
    payload = load_yaml_mapping(path or PRECISION_CONFIG_PATH).get("precision", {})
    if not isinstance(payload, dict):
        raise TypeError("precision must be a mapping")
    return PrecisionConfig(
        int_dtype=str(payload.get("int_dtype", "int32")).lower(),
        index_dtype=str(payload["index_dtype"]).lower(),
        float_dtype=payload.get("float_dtype", "float32"),
    )
