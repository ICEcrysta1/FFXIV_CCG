"""BC 训练、预热和损失函数共用的运行参数。"""

from __future__ import annotations

from dataclasses import dataclass, field

from .optimizer import OptimizerConfig
from .oversampling import OversamplingConfig
from .policy import PolicyRunConfig
from .precision import PRECISION_FLOAT32
from .repetition import RepetitionConfig
from .tensorboard import TensorBoardConfig


@dataclass(frozen=True)
class ActionQualityLossConfig:
    """按日志排名衰减错误动作的正向学习权重。"""

    enabled: bool = False
    scale: float = 0.6
    exponent: float = 4.0
    severity_weights: tuple[float, float, float] = (0.25, 0.5, 1.0)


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
class MTPConfig:
    """控制 BC 串行多步预测的额外动作数与辅助损失权重。"""

    enabled: bool = False
    depth: int = 2
    peak_weight: float = 0.3
    final_weight: float = 0.1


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
    mtp: MTPConfig = MTPConfig()
    ppg: PpgConfig = PpgConfig()
    tensorboard: TensorBoardConfig = field(default_factory=TensorBoardConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)

    @property
    def parameter_precision(self) -> str:
        """主干和输出头的参数精度与前向 autocast 精度分别保存。"""
        return PRECISION_FLOAT32 if self.fp32_gradients else self.precision
