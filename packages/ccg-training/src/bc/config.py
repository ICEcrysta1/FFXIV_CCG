"""预训练运行配置及其解析。"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path

from ccg_config.project import (
    load_root_dotenv,
    parse_strict_bool,
    resolve_env_bool,
)
from ccg_contracts.optimizer import parse_optimizer_settings
from ccg_contracts.policy import (
    load_policy_config,
    parse_policy_run_settings,
)
from ccg_contracts.repetition import parse_repetition_config
from ccg_contracts.tensorboard import TensorBoardConfig
from ccg_contracts.training import (
    MTPConfig,
    PpsConfig,
    RunConfig,
    RuntimeDebugConfig,
    ValuePreferenceConfig,
)

VAL_PPS_USE_KV_CACHE_ENV = "TRAINING_VAL_PPS_USE_KV_CACHE"


def _parse_value_preference_config(training: dict[str, object]) -> ValuePreferenceConfig:
    """读取技能价值辅助排序项。"""
    raw = training.get("value_preference", {})
    if not isinstance(raw, Mapping):
        raise TypeError("training.value_preference must be a mapping")
    return ValuePreferenceConfig(
        enabled=parse_strict_bool(
            raw.get("enabled", ValuePreferenceConfig.enabled), field_name="training.value_preference.enabled"
        ),
        loss_weight=_positive_number(
            raw.get("loss_weight", ValuePreferenceConfig.loss_weight), "training.value_preference.loss_weight", allow_zero=True,
        ),
        margin_scale=_positive_number(
            raw.get("margin_scale", ValuePreferenceConfig.margin_scale), "training.value_preference.margin_scale",
        ),
    )


def _parse_mtp_config(training: dict[str, object]) -> MTPConfig:
    raw = training.get("mtp", {})
    if not isinstance(raw, Mapping):
        raise TypeError("training.mtp must be a mapping")
    enabled = raw.get("enabled", MTPConfig.enabled)
    if not isinstance(enabled, bool):
        raise TypeError("training.mtp.enabled must be a boolean")
    depth = raw.get("depth", MTPConfig.depth)
    if isinstance(depth, bool) or not isinstance(depth, int):
        raise TypeError("training.mtp.depth must be an integer")
    if depth < 1:
        raise ValueError("training.mtp.depth must be >= 1")
    config = MTPConfig(
        enabled=enabled,
        depth=depth,
        peak_weight=_positive_number(raw.get("peak_weight", MTPConfig.peak_weight), "training.mtp.peak_weight"),
        final_weight=_positive_number(raw.get("final_weight", MTPConfig.final_weight), "training.mtp.final_weight"),
    )
    if config.final_weight > config.peak_weight:
        raise ValueError("training.mtp.final_weight must be <= training.mtp.peak_weight")
    return config


def _parse_pps_config(training: dict[str, object]) -> PpsConfig:
    """读取 PPS 评估参数及验证回放的机器本地 KV 开关。"""
    if "ppg" in training:
        raise ValueError("training.ppg 已移除，请使用 training.pps 并用 duration_seconds 设置木桩时长")
    raw = training.get("pps", {})
    if not isinstance(raw, Mapping):
        raise TypeError("training.pps must be a mapping")
    if "gcd_count" in raw:
        raise ValueError("training.pps.gcd_count 已移除，请使用 duration_seconds 设置木桩时长")
    return PpsConfig(
        enabled=parse_strict_bool(
            raw.get("enabled", PpsConfig.enabled), field_name="training.pps.enabled"
        ),
        duration_seconds=_positive_number(
            raw.get("duration_seconds", PpsConfig.duration_seconds), "training.pps.duration_seconds"
        ),
        normalization=_positive_number(
            raw.get("normalization", PpsConfig.normalization), "training.pps.normalization"
        ),
        use_kv_cache=resolve_env_bool(VAL_PPS_USE_KV_CACHE_ENV, default=PpsConfig.use_kv_cache),
    )


def _parse_runtime_debug_config(training: dict[str, object]) -> RuntimeDebugConfig:
    """读取运行时调试参数，不改变未启用时的配置校验。"""
    raw = training.get("runtime_debug", {}) or {}
    if not isinstance(raw, dict):
        raise TypeError("training.runtime_debug must be a mapping")
    config = RuntimeDebugConfig(
        enabled=parse_strict_bool(
            raw.get("enabled", RuntimeDebugConfig.enabled), field_name="training.runtime_debug.enabled"
        ),
        max_steps=int(raw.get("max_steps", RuntimeDebugConfig.max_steps)),
        synchronize=parse_strict_bool(
            raw.get("synchronize", RuntimeDebugConfig.synchronize), field_name="training.runtime_debug.synchronize"
        ),
        output_filename=str(
            raw.get("output_filename", RuntimeDebugConfig.output_filename)
        ).strip(),
    )
    if config.max_steps < 1:
        raise ValueError("training.runtime_debug.max_steps must be >= 1")
    if not config.output_filename:
        raise ValueError("training.runtime_debug.output_filename must not be empty")
    return config


def load_run_config(path: Path) -> RunConfig:
    """读取职业 YAML，并把相对路径解析到项目根目录。"""
    load_root_dotenv()
    path = Path(path).resolve()
    raw = load_policy_config(path, description="training config")

    training_raw, settings = parse_policy_run_settings(raw, config_path=path)
    fp32_gradients = training_raw.get("fp32_gradients", RunConfig.fp32_gradients)
    if not isinstance(fp32_gradients, bool):
        raise TypeError("training.fp32_gradients must be a boolean")

    num_workers = int(training_raw.get("num_workers", RunConfig.num_workers))
    prefetch_factor = int(training_raw.get("prefetch_factor", RunConfig.prefetch_factor))
    if num_workers < 0:
        raise ValueError("training.num_workers must be >= 0")
    if prefetch_factor < 1:
        raise ValueError("training.prefetch_factor must be >= 1")
    if "max_history" in training_raw:
        raise ValueError(
            "training.max_history is removed; configure model.context_capacity"
        )
    validation_files = training_raw.get("validation_files", RunConfig.validation_files)
    if (isinstance(validation_files, bool) or not isinstance(validation_files, int)
            or validation_files < 1):
        raise ValueError(
            f"training.validation_files must be a positive integer, got {validation_files!r}"
        )
    history_truncation_raw = training_raw.get("history_truncation", {}) or {}
    if not isinstance(history_truncation_raw, dict):
        raise TypeError("training.history_truncation must be a mapping")
    history_truncation_enabled = parse_strict_bool(
        history_truncation_raw.get("enabled", RunConfig.history_truncation_enabled),
        field_name="training.history_truncation.enabled",
    )
    history_truncation_probability = float(
        history_truncation_raw.get("probability", RunConfig.history_truncation_probability)
    )
    history_min_recent = int(history_truncation_raw.get("min_recent", RunConfig.history_min_recent))
    if not 0.0 <= history_truncation_probability <= 1.0:
        raise ValueError("training.history_truncation_probability must be between 0 and 1")
    if history_min_recent < 1:
        raise ValueError("training.history_min_recent must be >= 1")
    removed = {"candidate_order_file", "candidate_shuffle", "action_quality_loss"}.intersection(training_raw)
    if removed:
        raise ValueError("removed training options: " + ", ".join(sorted(removed)))

    return RunConfig(
        **settings,
        batch_size=int(training_raw.get("batch_size", RunConfig.batch_size)),
        max_epochs=int(training_raw.get("max_epochs", RunConfig.max_epochs)),
        history_truncation_enabled=history_truncation_enabled,
        history_truncation_probability=history_truncation_probability,
        history_min_recent=history_min_recent,
        **parse_optimizer_settings(
            raw,
            stage="bc",
            legacy=training_raw,
            default_learning_rate=RunConfig.learning_rate,
            default_weight_decay=RunConfig.weight_decay,
            default_warmup_steps=RunConfig.warmup_steps,
        ),
        validation_files=validation_files,
        fp32_gradients=fp32_gradients,
        activation_checkpoint_ffn=parse_strict_bool(
            training_raw.get("activation_checkpoint_ffn", RunConfig.activation_checkpoint_ffn),
            field_name="training.activation_checkpoint_ffn",
        ),
        activation_checkpoint_attention=parse_strict_bool(
            training_raw.get("activation_checkpoint_attention", RunConfig.activation_checkpoint_attention),
            field_name="training.activation_checkpoint_attention",
        ),
        activation_checkpoint_attention_block=parse_strict_bool(
            training_raw.get("activation_checkpoint_attention_block", RunConfig.activation_checkpoint_attention_block),
            field_name="training.activation_checkpoint_attention_block",
        ),
        runtime_debug=_parse_runtime_debug_config(training_raw),
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        persistent_workers=parse_strict_bool(
            training_raw.get("persistent_workers", RunConfig.persistent_workers),
            field_name="training.persistent_workers",
        ),
        pin_memory=parse_strict_bool(
            training_raw.get("pin_memory", RunConfig.pin_memory),
            field_name="training.pin_memory",
        ),
        repetition=parse_repetition_config(training_raw.get("repetition")),
        value_preference=_parse_value_preference_config(training_raw),
        mtp=_parse_mtp_config(training_raw),
        pps=_parse_pps_config(training_raw),
        tensorboard=TensorBoardConfig.from_mapping(training_raw.get("tensorboard")),
    )


def _positive_number(value: object, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    number = float(value)
    if not math.isfinite(number) or (number < 0 if allow_zero else number <= 0):
        bound = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{name} must be {bound} and finite")
    return number
