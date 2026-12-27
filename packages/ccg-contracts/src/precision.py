"""模型计算精度与缓存张量 dtype 的配置和解析。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ccg_config.project import PROJECT_ROOT
from ccg_config.yaml import read_yaml, reject_unknown_keys

PRECISION_CONFIG_PATH = PROJECT_ROOT / "config" / "precision.yaml"

# IEEE 754 单精度的正规数边界，读取配置时无需加载 PyTorch。
FP32_MIN_NORMAL = float.fromhex("0x1p-126")
FP32_MAX = float.fromhex("0x1.fffffep+127")

PRECISION_BF16 = "bf16"
PRECISION_FLOAT32 = "float32"
PRECISION_FLOAT16 = "float16"
MODEL_DTYPES = {
    PRECISION_BF16: "bfloat16",
    PRECISION_FLOAT32: "float32",
    PRECISION_FLOAT16: "float16",
}
SUPPORTED_PRECISIONS = tuple(MODEL_DTYPES)
_PRECISION_ALIASES = {"bfloat16": PRECISION_BF16, "fp32": PRECISION_FLOAT32, "fp16": PRECISION_FLOAT16}


def require_model_precision(value: object, *, field_name: str = "precision") -> str:
    """已保存的精度必须是规范名称，别名只在配置输入时解析。"""
    if not isinstance(value, str) or value not in MODEL_DTYPES:
        raise ValueError(f"unsupported {field_name}: {value!r}")
    return value


def normalize_model_precision(value: object, *, field_name: str = "precision") -> str:
    """将 YAML 精度别名统一为模型和 checkpoint 使用的名称。"""
    name = str(value).strip().lower()
    name = _PRECISION_ALIASES.get(name, name)
    if name not in MODEL_DTYPES:
        raise ValueError(f"{field_name} must be one of {', '.join(SUPPORTED_PRECISIONS)}, got {value!r}")
    return name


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
        if precision != PRECISION_FLOAT32:
            raise ValueError("precision.float_dtype must be float32 for training caches")
        object.__setattr__(self, "float_dtype", precision)


def load_precision_config(path: Path | None = None) -> PrecisionConfig:
    """读取缓存张量精度配置。"""
    raw = read_yaml(path or PRECISION_CONFIG_PATH)
    reject_unknown_keys(raw, {"precision"}, section="tensor settings")
    payload = raw["precision"]
    reject_unknown_keys(payload, PrecisionConfig.__dataclass_fields__, section="precision")
    return PrecisionConfig(
        int_dtype=str(payload.get("int_dtype", "int32")).lower(),
        index_dtype=str(payload["index_dtype"]).lower(),
        float_dtype=payload.get("float_dtype", "float32"),
    )
