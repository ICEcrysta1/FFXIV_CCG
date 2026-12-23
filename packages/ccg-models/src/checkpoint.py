"""分析、回放和导出共用的策略权重与输入契约。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ccg_config.policy import ModelConfig
from ccg_config.repetition import RepetitionConfig
from ccg_contracts.data_spec import DataSpec
from ccg_kernels.pytorch.backend import torch

from .input_contract import ModelInputContract
from .model import CausalPolicyModel
from .precision import set_parameter_dtype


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
