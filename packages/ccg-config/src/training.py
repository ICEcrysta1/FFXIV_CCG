"""预训练运行配置及其解析。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .action_quality import ActionQualityLossConfig, parse_action_quality_loss_config
from .optimizer import OptimizerConfig, parse_optimizer_settings
from .oversampling import OversamplingConfig, parse_oversampling_config
from .policy import (
    PolicyRunConfig,
    load_policy_config,
    parse_policy_run_settings,
)
from .precision import PRECISION_FLOAT32
from .project import (
    load_root_dotenv,
    parse_strict_bool,
    resolve_env_bool,
)
from .repetition import RepetitionConfig, parse_repetition_config
from .tensorboard import TensorBoardConfig

VAL_PPG_USE_KV_CACHE_ENV = "TRAINING_VAL_PPG_USE_KV_CACHE"


@dataclass(frozen=True)
class RuntimeDebugConfig:
    """控制训练运行时显存调试。"""

    enabled: bool = False
    max_steps: int = 1
    synchronize: bool = True
    output_filename: str = "runtime_memory.jsonl"


@dataclass(frozen=True)
class ValuePreferenceConfig:
    """控制技能 value 辅助排序损失。"""

    enabled: bool = False
    loss_weight: float = 0.05
    margin_scale: float = 0.25


@dataclass(frozen=True)
class PpgConfig:
    """控制训练期间的验证集 PPG 与空场景自回归 PPG 评估。"""

    enabled: bool = True
    gcd_count: int = 128
    normalization: float = 1000.0
    use_kv_cache: bool = False


@dataclass(frozen=True)
class RunConfig(PolicyRunConfig):
    """职业配置文件对应的训练运行参数。"""

    batch_size: int = 32
    max_epochs: int = 50
    history_truncation_enabled: bool = False
    history_truncation_probability: float = 0.0
    history_min_recent: int = 1
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 500
    # 从 .cache/VAL 独立读取的固定验证文件数。
    validation_files: int = 100
    # BC 以 FP32 参数累积梯度，前向仍按 precision 使用 autocast。
    fp32_gradients: bool = False
    activation_checkpoint_ffn: bool = False
    activation_checkpoint_attention: bool = False
    activation_checkpoint_attention_block: bool = False
    runtime_debug: RuntimeDebugConfig = field(default_factory=RuntimeDebugConfig)
    num_workers: int = 0
    prefetch_factor: int = 2
    persistent_workers: bool = True
    pin_memory: bool = True
    oversampling: OversamplingConfig | None = None
    repetition: RepetitionConfig = field(default_factory=RepetitionConfig)
    action_quality_loss: ActionQualityLossConfig = field(default_factory=ActionQualityLossConfig)
    value_preference: ValuePreferenceConfig = ValuePreferenceConfig()
    ppg: PpgConfig = PpgConfig()
    tensorboard: TensorBoardConfig = field(default_factory=TensorBoardConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)

    @property
    def parameter_precision(self) -> str:
        """主干和输出头的参数精度与前向 autocast 精度分别保存。"""
        return PRECISION_FLOAT32 if self.fp32_gradients else self.precision


def _parse_value_preference_config(training: dict[str, object]) -> ValuePreferenceConfig:
    """读取技能价值辅助排序项。"""
    raw = training.get("value_preference", {}) or {}
    if not isinstance(raw, dict):
        raise TypeError("training.value_preference must be a mapping")
    config = ValuePreferenceConfig(
        enabled=parse_strict_bool(
            raw.get("enabled", ValuePreferenceConfig.enabled), field_name="training.value_preference.enabled"
        ),
        loss_weight=float(raw.get("loss_weight", ValuePreferenceConfig.loss_weight)),
        margin_scale=float(raw.get("margin_scale", ValuePreferenceConfig.margin_scale)),
    )
    if config.loss_weight < 0.0:
        raise ValueError("training.value_preference.loss_weight must be >= 0")
    if config.margin_scale <= 0.0:
        raise ValueError("training.value_preference.margin_scale must be > 0")
    return config


def _parse_ppg_config(training: dict[str, object]) -> PpgConfig:
    """读取 PPG 评估参数及验证回放的机器本地 KV 开关。"""
    raw = training.get("ppg", {}) or {}
    if not isinstance(raw, dict):
        raise TypeError("training.ppg must be a mapping")
    config = PpgConfig(
        enabled=parse_strict_bool(
            raw.get("enabled", PpgConfig.enabled), field_name="training.ppg.enabled"
        ),
        gcd_count=int(raw.get("gcd_count", PpgConfig.gcd_count)),
        normalization=float(raw.get("normalization", PpgConfig.normalization)),
        use_kv_cache=resolve_env_bool(VAL_PPG_USE_KV_CACHE_ENV, default=False),
    )
    if config.gcd_count < 1:
        raise ValueError("training.ppg.gcd_count must be >= 1")
    if config.normalization <= 0.0:
        raise ValueError("training.ppg.normalization must be > 0")
    return config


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
    removed = {"candidate_order_file", "candidate_shuffle"}.intersection(training_raw)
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
        oversampling=parse_oversampling_config(raw.get("oversampling"), config_path=path),
        repetition=parse_repetition_config(training_raw.get("repetition")),
        action_quality_loss=parse_action_quality_loss_config(
            training_raw, raw.get("action_quality")
        ),
        value_preference=_parse_value_preference_config(training_raw),
        ppg=_parse_ppg_config(training_raw),
        tensorboard=TensorBoardConfig.from_mapping(training_raw.get("tensorboard")),
    )
