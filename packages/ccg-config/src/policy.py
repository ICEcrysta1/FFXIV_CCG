"""策略模型架构配置与模型配置文件解析。"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from .precision import FP32_MAX, FP32_MIN_NORMAL, normalize_model_precision
from .project import (
    PROJECT_JOB_TAG_ENV,
    PROJECT_MODEL_VARIANT_ENV,
    PROJECT_ROOT,
    load_root_dotenv,
    load_yaml_mapping,
    parse_strict_bool,
    resolve_project_job_tag,
    resolve_project_model_variant,
    resolve_project_path,
)

POLICY_MODEL_ROOT = PROJECT_ROOT / "config" / "models"
POLICY_MODEL_CHECKPOINT_ENV = "TRAINING_MODEL_CHECKPOINT"
POLICY_DEVICE_ENV = "TRAINING_DEVICE"
POLICY_CACHE_ROOT_ENV = "TRAINING_CACHE_ROOT"

# Transformer 主干 FFN 的激活选项；独立输入编码只使用线性投影与归一化。
TRANSFORMER_ACTIVATIONS = ("gelu", "relu", "swiglu")
HYPER_CONNECTION_CONFIG_FIELDS = ("hc_mult", "hc_sinkhorn_iters", "hc_eps")


_DATA_DERIVED_KEYS = {
    "num_actions",
    "state_dim",
    "scene_dim",
    "skill_feat_dim",
    "num_scene_types",
}


def _parse_qk_norm_scale(value: object) -> float:
    """解析 Q/K 共用的正有限尺度，避免布尔值被 float() 静默接受。"""
    message = "model.qk_norm_scale must be finite and positive"
    if isinstance(value, bool):
        # 架构配置错误统一使用 ValueError，与 checkpoint/续训校验保持一致。
        raise ValueError(message)  # noqa: TRY004
    try:
        scale = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(message)
    return scale


def _parse_positive_fp32(value: object, *, field_name: str) -> float:
    """解析以 FP32 使用的正常正数，禁止布尔值和非有限数值。"""
    message = f"{field_name} must be finite and positive within the FP32 normal range"
    if isinstance(value, bool):
        raise ValueError(message)  # noqa: TRY004
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not FP32_MIN_NORMAL <= number <= FP32_MAX:
        raise ValueError(message)
    return number


def _parse_history_integer(value: object, *, field_name: str) -> int:
    """架构与窗口计数仅接受整数，禁止布尔值与浮点截断。"""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")
    return value


@dataclass(frozen=True)
class ModelConfig:
    """只保存策略模型架构超参数，数据维度由 DataSpec 提供。"""

    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    num_kv_heads: int = 1
    ff_dim: int = 1024
    transformer_norm_first: bool = True
    transformer_activation: str = "gelu"
    swiglu_limit: float = 10.0
    full_attention_residuals: bool = False
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    dropout: float = 0.1
    rope_theta: float = 10_000.0
    qk_norm_scale: float = 1.2
    logit_softcap: float = 15.0
    context_capacity: int = 1024
    history_reset_keep: int = 8

    def __post_init__(self) -> None:
        if self.ff_dim < 1:
            raise ValueError("model.ff_dim must be positive")
        if self.transformer_activation not in TRANSFORMER_ACTIVATIONS:
            raise ValueError("model.transformer_activation must be gelu, relu or swiglu")
        _parse_history_integer(self.context_capacity, field_name="model.context_capacity")
        _parse_history_integer(self.history_reset_keep, field_name="model.history_reset_keep")
        if self.history_reset_keep < 1:
            raise ValueError("model.history_reset_keep must be >= 1")
        if self.context_capacity < 2 * self.history_reset_keep + 1:
            raise ValueError("model.context_capacity must be >= 2 * model.history_reset_keep + 1")
        if self.n_heads <= 0:
            raise ValueError("model.n_heads must be positive")
        if self.num_kv_heads <= 0 or self.num_kv_heads > self.n_heads:
            raise ValueError("model.num_kv_heads must be between 1 and model.n_heads")
        if self.n_heads % self.num_kv_heads != 0:
            raise ValueError("model.n_heads must be divisible by model.num_kv_heads")
        if self.d_model <= 0 or self.d_model % self.n_heads:
            raise ValueError("model.d_model must be positive and divisible by model.n_heads")
        if self.rope_theta <= 1.0:
            raise ValueError("model.rope_theta must be greater than 1")
        object.__setattr__(self, "qk_norm_scale", _parse_qk_norm_scale(self.qk_norm_scale))
        if not self.transformer_norm_first:
            raise ValueError("model requires transformer_norm_first=true")
        for name in ("logit_softcap", "swiglu_limit", "hc_eps"):
            object.__setattr__(
                self, name,
                _parse_positive_fp32(getattr(self, name), field_name=f"model.{name}"),
            )
        for name in ("hc_mult", "hc_sinkhorn_iters"):
            value = _parse_history_integer(getattr(self, name), field_name=f"model.{name}")
            minimum = 2 if name == "hc_mult" else 1
            if value < minimum:
                raise ValueError(f"model.{name} must be >= {minimum}")

    @classmethod
    def from_saved(cls, raw: object) -> ModelConfig:
        """权重和部署包必须保存影响前向结果的字段，不能用本地默认值补齐。"""
        if not isinstance(raw, Mapping):
            raise TypeError("checkpoint missing model_config")
        missing = [key for key in HYPER_CONNECTION_CONFIG_FIELDS if key not in raw]
        if missing:
            raise ValueError("model_config missing hyper-connection fields: " + ", ".join(missing))
        for key in ("context_capacity", "history_reset_keep", "qk_norm_scale", "logit_softcap", "swiglu_limit"):
            if key not in raw:
                raise ValueError(f"missing model.{key} in saved model_config")
        if not isinstance(raw.get("full_attention_residuals"), bool):
            raise ValueError("model_config.full_attention_residuals must be a saved boolean")  # noqa: TRY004
        if isinstance(raw["hc_eps"], bool) or not isinstance(raw["hc_eps"], (int, float)):
            raise ValueError("model_config.hc_eps must be a finite positive number")  # noqa: TRY004
        return cls.from_mapping(raw)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object] | None = None) -> ModelConfig:
        """从 YAML 的 ``model`` mapping 解析共享架构配置。"""
        values = {} if raw is None else raw
        if not isinstance(values, Mapping):
            raise TypeError("model config section must be a mapping")
        if "position_encoding" in values:
            raise ValueError("model.position_encoding is removed; the model always uses RoPE")
        if "max_sequence_length" in values:
            raise ValueError(
                "model.max_sequence_length is removed; configure model.context_capacity"
            )
        if "max_history" in values:
            raise ValueError("model.max_history is removed; configure model.context_capacity")
        if "max_history_actions" in values:
            raise ValueError("model.max_history_actions is removed; configure model.context_capacity")
        removed_capacities = {"scene_capacity", "history_capacity"}.intersection(values)
        if removed_capacities:
            raise ValueError(
                "removed model capacity options: " + ", ".join(sorted(removed_capacities))
                + "; configure model.context_capacity"
            )
        if "pair_embedding_dim" in values:
            raise ValueError(
                "model.pair_embedding_dim is removed; skill/state tokens use model.d_model directly"
            )
        removed = {
            "pair_fusion", "output_adapter", "num_candidates", "scorer_use_raw_projection",
            "scorer_use_candidate_hidden", "position_id_semantics", "time_delta_scale",
            "residual_mix_r_start", "residual_mix_r_end",
            "residual_mix_a_start", "residual_mix_a_end",
        }.intersection(values)
        if removed:
            raise ValueError("removed model options: " + ", ".join(sorted(removed)))
        derived_keys = sorted(_DATA_DERIVED_KEYS.intersection(values))
        if derived_keys:
            raise ValueError(
                "model config must not declare cache-derived dimensions: "
                + ", ".join(derived_keys)
            )
        options = {key: value for key, value in values.items() if key in cls.__dataclass_fields__}
        for key in ("d_model", "n_layers", "n_heads", "num_kv_heads", "ff_dim"):
            if key in options:
                options[key] = int(options[key])
        for key in ("dropout", "rope_theta"):
            if key in options:
                options[key] = float(options[key])
        for key in ("transformer_norm_first", "full_attention_residuals"):
            if key in options:
                options[key] = parse_strict_bool(options[key], field_name=f"model.{key}")
        if "transformer_activation" in options:
            options["transformer_activation"] = str(options["transformer_activation"]).strip().lower()
        return cls(**options)


def load_model_config(path: Path) -> ModelConfig:
    """读取只包含策略模型架构部分的项目 YAML。"""
    raw = load_policy_config(path)
    return ModelConfig.from_mapping(raw.get("model"))


@dataclass(frozen=True)
class PolicyRunConfig:
    """BC 与 GRPO 共用的运行参数。"""

    raw_data_dir: Path
    output_dir: Path
    job_tag: str | None
    max_files: int | None = None
    model_variant: str | None = None
    seed: int = 42
    precision: str = "float32"
    compiled_cache_shard_size: int = 512
    compiled_cache_max_shards: int = 8
    model: ModelConfig = field(default_factory=ModelConfig)
    config_path: Path | None = None


def resolve_policy_output_dir(raw: Mapping[str, object]) -> Path:
    """从已读取的策略配置定位 BC 的 checkpoint 目录。"""
    return resolve_project_path(raw.get("output_dir", "artifacts/checkpoints"))


def parse_compiled_cache_settings(training: Mapping[str, object]) -> tuple[int, int]:
    """训练与回放共用分片大小和内存缓存上限。"""
    if "compiled_cache_workers" in training:
        raise ValueError("training.compiled_cache_workers is removed; set CONVERT_FFLOGS_WORKERS in .env")
    shard_size = int(training.get("compiled_cache_shard_size", PolicyRunConfig.compiled_cache_shard_size))
    max_shards = int(training.get("compiled_cache_max_shards", PolicyRunConfig.compiled_cache_max_shards))
    if shard_size < 1:
        raise ValueError("training.compiled_cache_shard_size must be >= 1")
    if max_shards < 1:
        raise ValueError("training.compiled_cache_max_shards must be >= 1")
    return shard_size, max_shards


def parse_policy_run_settings(
    raw: Mapping[str, object],
    *,
    config_path: Path,
) -> tuple[dict[str, object], dict[str, object]]:
    """校验共享配置，返回 training 节和构造运行配置所需的公共参数。"""
    model = raw.get("model")
    training = raw.get("training")
    if training is None:
        training = {}
    if not isinstance(training, dict) or (model is not None and not isinstance(model, Mapping)):
        raise TypeError("model and training config sections must be mappings")
    shard_size, max_shards = parse_compiled_cache_settings(training)
    max_files = training.get("max_files")
    if max_files is not None:
        if isinstance(max_files, bool) or not isinstance(max_files, int):
            raise ValueError(f"training.max_files must be a positive integer or null, got {max_files!r}")
        if max_files < 1:
            raise ValueError(f"training.max_files must be >= 1 or null, got {max_files!r}")
    return training, {
        "raw_data_dir": resolve_project_path(raw.get("raw_data_dir", "")),
        "output_dir": resolve_policy_output_dir(raw),
        "job_tag": None if raw.get("job_tag") is None else str(raw["job_tag"]),
        "max_files": max_files,
        "seed": int(training.get("seed", PolicyRunConfig.seed)),
        "precision": normalize_model_precision(
            raw.get("precision", training.get("precision", PolicyRunConfig.precision))
        ),
        "compiled_cache_shard_size": shard_size,
        "compiled_cache_max_shards": max_shards,
        "model": ModelConfig.from_mapping(model),
        "config_path": config_path,
    }


def _merge_policy_config(
    base: Mapping[str, object],
    overlay: Mapping[str, object],
) -> dict[str, object]:
    """递归合并拆分后的模型、训练与 GRPO 配置。"""
    merged = dict(base)
    for key, value in overlay.items():
        previous = merged.get(key)
        if isinstance(previous, Mapping) and isinstance(value, Mapping):
            merged[key] = _merge_policy_config(previous, value)
        else:
            merged[key] = value
    return merged


def load_policy_config(
    path: Path | None = None,
    *,
    description: str = "policy model config",
) -> dict[str, object]:
    """按清单顺序合并策略配置，子文件路径相对于声明它的 YAML。"""
    resolved_path = resolve_policy_model_config_path() if path is None else Path(path).resolve()
    raw = load_yaml_mapping(resolved_path, description=description)
    references = (
        "model_config",
        "training_config",
        "optimizer_config",
        "grpo_config",
        "action_quality_config",
    )
    merged = {key: value for key, value in raw.items() if key not in references}
    for reference_key in references:
        reference = raw.get(reference_key)
        if reference is None:
            continue
        if not isinstance(reference, (str, Path)) or not str(reference).strip():
            raise ValueError(f"{reference_key} must be a non-empty relative path")
        child_path = (resolved_path.parent / str(reference)).resolve()
        child = load_yaml_mapping(child_path, description=reference_key)
        merged = _merge_policy_config(merged, child)
    return merged


def resolve_policy_model_config_path(explicit_path: Path | None = None) -> Path:
    """按 ``.env`` 的职业标签和模型变体解析策略模型 YAML。"""
    if explicit_path is not None:
        path = resolve_project_path(explicit_path)
    else:
        job_tag = resolve_project_job_tag()
        variant = resolve_project_model_variant()
        path = POLICY_MODEL_ROOT / job_tag / variant / "config.yaml"
        if not path.is_file():
            job_root = POLICY_MODEL_ROOT / job_tag
            available = sorted(
                child.name
                for child in job_root.iterdir()
                if child.is_dir() and (child / "config.yaml").is_file()
            ) if job_root.is_dir() else []
            suffix = f"; available variants: {', '.join(available)}" if available else ""
            raise FileNotFoundError(
                f"no policy model config found for job {job_tag!r}, "
                f"variant {variant!r}: {path}{suffix}"
            )
    if not path.is_file():
        raise FileNotFoundError(f"policy model config not found: {path}")
    return path


def resolve_policy_model_identity(config_path: Path) -> tuple[str, str]:
    """从策略模型路径解析并校验职业与模型变体。"""
    models_root = POLICY_MODEL_ROOT.resolve()
    resolved_path = Path(config_path).resolve()
    try:
        relative_path = resolved_path.relative_to(models_root)
    except ValueError as exc:
        raise ValueError(
            "policy model config must live under "
            f"{models_root}, got {resolved_path}"
        ) from exc
    if (
        len(relative_path.parts) < 3
        or not relative_path.parts[0]
        or not relative_path.parts[1]
    ):
        raise ValueError(
            "cannot derive policy model job tag and variant from model config: "
            f"{resolved_path}"
        )
    path_job_tag = relative_path.parts[0]
    path_variant = relative_path.parts[1]
    job_tag = resolve_project_job_tag()
    if job_tag != path_job_tag:
        raise ValueError(
            f"{PROJECT_JOB_TAG_ENV}={job_tag!r} does not match policy model path job "
            f"{path_job_tag!r}: {resolved_path}"
        )
    variant = resolve_project_model_variant()
    if variant != path_variant:
        raise ValueError(
            f"{PROJECT_MODEL_VARIANT_ENV}={variant!r} does not match policy model path "
            f"variant {path_variant!r}: {resolved_path}"
        )
    return job_tag, variant


def validate_policy_model_variant(
    payload: Mapping[str, object],
    expected_variant: str,
    *,
    artifact_name: str,
) -> None:
    """校验模型产物记录的变体，禁止同职业不同变体混用。"""
    actual_variant = payload.get("model_variant")
    if not isinstance(actual_variant, str) or not actual_variant.strip():
        raise ValueError(
            f"{artifact_name} missing model_variant; regenerate it with the current "
            "model configuration"
        )
    actual_variant = actual_variant.strip()
    if actual_variant != expected_variant:
        raise ValueError(
            f"{artifact_name} model_variant {actual_variant!r} does not match "
            f"configured model_variant {expected_variant!r}"
        )


def resolve_policy_device(explicit_device: str | None = None) -> str:
    """解析策略运行设备。"""
    load_root_dotenv()
    device = (explicit_device or os.environ.get(POLICY_DEVICE_ENV, "cuda")).strip().lower()
    if device not in {"cuda", "cpu"}:
        raise ValueError(f"{POLICY_DEVICE_ENV} must be cuda or cpu, got {device!r}")
    return device


def resolve_policy_cache_dir(job_tag: str) -> Path:
    """解析按职业隔离的策略输入缓存目录。"""
    load_root_dotenv()
    raw_root = os.environ.get(POLICY_CACHE_ROOT_ENV, "data/human/job")
    return resolve_project_path(raw_root) / str(job_tag) / ".cache"


def resolve_policy_grpo_dir(job_tag: str) -> Path:
    """解析按职业隔离的 GRPO rollout 持久化目录。"""
    return resolve_policy_cache_dir(job_tag).parent / "grpo"


def resolve_policy_checkpoint_path(
    output_dir: Path | None = None,
    explicit_name: str | None = None,
) -> Path:
    """按 BC 输出目录定位 checkpoint，未传目录时读取当前策略配置。"""
    load_root_dotenv()
    checkpoint_name = explicit_name or os.environ.get(
        POLICY_MODEL_CHECKPOINT_ENV,
        "best.pt",
    )
    checkpoint_path = Path(checkpoint_name)
    if checkpoint_path.is_absolute():
        return checkpoint_path
    if output_dir is None:
        output_dir = resolve_policy_output_dir(load_policy_config())
    return output_dir / checkpoint_path
