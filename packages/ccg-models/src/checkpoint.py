"""分析与推理共用的策略权重和输入契约。"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass

from ccg_contracts.data_spec import DataSpec
from ccg_contracts.policy import ModelConfig
from ccg_contracts.precision import (
    PRECISION_FLOAT32,
    require_model_precision,
)
from ccg_contracts.repetition import RepetitionConfig
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.execution import inference_precision
from ccg_kernels.pytorch.precision import model_dtype

from .input_contract import ModelInputContract
from .model import CausalPolicyModel
from .precision import set_parameter_dtype

logger = logging.getLogger(__name__)


def checkpoint_epoch(checkpoint: Mapping[str, object]) -> int:
    """校验并返回载荷中的 epoch；续训校验与列目录共用这一条规则。"""
    epoch = checkpoint.get("epoch")
    if isinstance(epoch, bool):
        raise TypeError("resume checkpoint epoch must be an integer")
    if not isinstance(epoch, int):
        raise ValueError("resume checkpoint epoch must be an integer")  # noqa: TRY004 -- 保留已保存无效轮次的异常契约。
    if epoch < 1:
        raise ValueError("resume checkpoint epoch must be >= 1")
    return epoch


@dataclass(frozen=True)
class ModelCheckpoint:
    config: ModelConfig
    data_spec: DataSpec
    input_contract: ModelInputContract
    state_dict: Mapping[str, torch.Tensor]
    vocab_size: int
    training_precision: str
    parameter_precision: str

    @classmethod
    def from_mapping(cls, checkpoint: Mapping[str, object]) -> ModelCheckpoint:
        if not isinstance(checkpoint, Mapping):
            raise TypeError("model checkpoint must be a mapping")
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
        precision = require_model_precision(
            checkpoint.get("training_precision"), field_name="checkpoint training_precision",
        )
        parameter_precision = require_model_precision(
            checkpoint.get("training_parameter_precision"), field_name="checkpoint training_parameter_precision",
        )
        if parameter_precision not in (PRECISION_FLOAT32, precision):
            raise ValueError("checkpoint training_parameter_precision must be float32 or match training_precision")
        return cls(config, data_spec, contract, weights, vocab_size, precision, parameter_precision)

    def load_model(
        self,
        *,
        device: torch.device,
        precision: str | None = None,
        repetition: RepetitionConfig | None = None,
    ) -> tuple[CausalPolicyModel, str]:
        """恢复策略与实际计算精度，CUDA 显存不足时从原权重在 CPU 重建。"""
        requested = self.training_precision if precision is None else precision
        precision = inference_precision(device, requested)
        parameter_dtype = model_dtype(self.parameter_precision if self.training_precision == precision else precision)
        model = self._load_weights(parameter_dtype, repetition)
        if device.type == "cpu":
            return model, precision
        try:
            model.to(device=device)
        except torch.cuda.OutOfMemoryError:
            if device.type != "cuda":
                raise
        else:
            return model, precision
        logger.warning("模型无法装入 CUDA 显存，改用 CPU")
        del model
        return self._load_weights(torch.float32, repetition), PRECISION_FLOAT32

    def _load_weights(self, dtype: torch.dtype, repetition: RepetitionConfig | None) -> CausalPolicyModel:
        with torch.device("cpu"):
            model = CausalPolicyModel(self.data_spec, self.config, self.vocab_size, repetition=repetition).float()
        set_parameter_dtype(model, dtype)
        model.load_state_dict(self.state_dict, strict=True)
        return model.eval()
