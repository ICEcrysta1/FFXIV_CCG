"""分析、回放和导出共用的策略权重与输入契约。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ccg_contracts.data_spec import DataSpec
from ccg_contracts.policy import ModelConfig
from ccg_contracts.repetition import RepetitionConfig
from ccg_kernels.pytorch.backend import torch

from .input_contract import ModelInputContract
from .model import CausalPolicyModel
from .precision import set_parameter_dtype


class UnknownMaxFiles:
    """旧 checkpoint 未记录训练数据上限时使用的哨兵。"""

    def __repr__(self) -> str:
        return "UNKNOWN_MAX_FILES"


UNKNOWN_MAX_FILES = UnknownMaxFiles()


@dataclass(frozen=True)
class CheckpointCandidate:
    """目录扫描得到的 checkpoint 元数据，不包含已加载权重。"""

    path: Path
    epoch: int
    max_files: int | None | UnknownMaxFiles
    validation_files: int | None
    is_grpo: bool


def checkpoint_epoch(checkpoint: Mapping[str, object]) -> int:
    """校验并返回载荷中的 epoch；续训校验与列目录共用这一条规则。"""
    epoch = checkpoint.get("epoch")
    if isinstance(epoch, bool):
        raise TypeError("resume checkpoint epoch must be an integer")
    try:
        normalized_epoch = int(epoch)
    except (TypeError, ValueError) as exc:
        raise ValueError("resume checkpoint epoch must be an integer") from exc
    if normalized_epoch < 1:
        raise ValueError("resume checkpoint epoch must be >= 1")
    return normalized_epoch


def checkpoint_data_counts(checkpoint: Mapping[str, object]) -> tuple[int | None | UnknownMaxFiles, int | None]:
    """缺少 max_files 表示训练上限未知，显式保存的 null 才表示不限量。"""
    config = checkpoint.get("run_config", {})
    if not isinstance(config, Mapping):
        raise TypeError("resume checkpoint run_config must be a mapping")
    maximum = config.get("max_files", UNKNOWN_MAX_FILES)
    if maximum is not UNKNOWN_MAX_FILES and maximum is not None and (
        isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 1
    ):
        raise ValueError("resume checkpoint run_config.max_files must be a positive integer or null")
    validation = config.get("validation_files")
    if "validation_files" in config and (
        isinstance(validation, bool) or not isinstance(validation, int) or validation < 1
    ):
        raise ValueError("resume checkpoint run_config.validation_files must be positive")
    return maximum, validation


@dataclass(frozen=True)
class ModelCheckpoint:
    config: ModelConfig
    data_spec: DataSpec
    input_contract: ModelInputContract
    state_dict: Mapping[str, torch.Tensor]
    vocab_size: int

    @classmethod
    def from_mapping(cls, checkpoint: Mapping[str, object]) -> ModelCheckpoint:
        # 先检查输入版本，旧字段不能按当前 DataSpec 解释。
        contract = ModelInputContract.from_checkpoint(checkpoint)
        config = ModelConfig.from_saved(checkpoint.get("model_config"))
        spec = checkpoint.get("data_spec")
        weights = checkpoint.get("model_state_dict")
        if not isinstance(spec, Mapping) or not isinstance(weights, Mapping):
            raise ValueError("checkpoint missing data_spec or model_state_dict")  # noqa: TRY004
        data_spec = DataSpec.from_dict(dict(spec))
        contract.assert_matches_data_spec(data_spec)
        embedding = weights.get("input_encoder.skill_embed.weight")
        if not isinstance(embedding, torch.Tensor) or embedding.ndim != 2:
            raise ValueError("checkpoint missing skill embedding weight")
        vocab_size = int(embedding.shape[0])
        contract.assert_matches_embedding(vocab_size)
        return cls(config, data_spec, contract, weights, vocab_size)

    def load_model(
        self, *, parameter_dtype: torch.dtype, device: torch.device | None = None,
        repetition: RepetitionConfig | None = None,
    ) -> CausalPolicyModel:
        model = CausalPolicyModel(self.data_spec, self.config, self.vocab_size, repetition=repetition)
        model.load_state_dict(self.state_dict, strict=True)
        if device is not None:
            model.to(device=device)
        set_parameter_dtype(model, parameter_dtype)
        return model.eval()
