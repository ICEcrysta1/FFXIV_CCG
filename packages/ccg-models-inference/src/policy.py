"""加载策略模型并执行调用方准备好的张量 batch。"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from ccg_contracts.context_fields import MODEL_INPUT_NAMES
from ccg_contracts.precision import PRECISION_FLOAT32, require_model_precision
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.execution import (
    autocast_context,
    inference_precision,
    move_batch,
    preferred_torch_device,
)
from ccg_kernels.pytorch.serialization import safe_torch_load
from ccg_models.checkpoint import ModelCheckpoint
from ccg_models.precision import checkpoint_parameter_dtype

if TYPE_CHECKING:
    from ccg_contracts.data_spec import DataSpec
    from ccg_models.input_contract import ModelInputContract
    from ccg_models.model import CausalPolicyModel

logger = logging.getLogger(__name__)


class PolicyInference:
    """在固定设备和精度上反复执行策略张量前向。"""

    def __init__(self, checkpoint_path: str | Path):
        checkpoint = safe_torch_load(Path(checkpoint_path).expanduser().resolve(strict=True))
        if not isinstance(checkpoint, Mapping):
            raise TypeError("model checkpoint must be a mapping")
        saved = ModelCheckpoint.from_mapping(checkpoint)

        trained_precision = require_model_precision(
            checkpoint.get("training_precision", PRECISION_FLOAT32),
            field_name="checkpoint training_precision",
        )
        device = preferred_torch_device()
        precision = inference_precision(device, trained_precision)
        dtype = checkpoint_parameter_dtype(checkpoint, precision=precision)
        model = saved.load_model(parameter_dtype=dtype)
        if device.type == "cuda":
            try:
                model.to(device=device)
            except torch.cuda.OutOfMemoryError:
                logger.warning("模型无法装入 CUDA 显存，改用 CPU")
                precision = PRECISION_FLOAT32
                device = torch.device("cpu")
            if device.type == "cpu":
                # CUDA 搬运可能已经修改部分参数，重新使用原始权重。
                del model
                model = saved.load_model(parameter_dtype=torch.float32)
        self._bind_model(model, data_spec=saved.data_spec, input_contract=saved.input_contract, precision=precision)

    @classmethod
    def from_model(
        cls,
        model: CausalPolicyModel,
        *,
        data_spec: DataSpec,
        input_contract: ModelInputContract,
        precision: str,
    ) -> PolicyInference:
        """复用当前设备上的模型和权重，评估模式由调用方管理。"""
        if model.data_spec != data_spec:
            raise ValueError("inference data spec differs from the shared model")
        input_contract.assert_matches_data_spec(data_spec)
        input_contract.assert_matches_embedding(model.input_encoder.skill_embed.num_embeddings)
        weight = model.output_head.weight
        resolved_precision = inference_precision(weight.device, precision)
        if resolved_precision == PRECISION_FLOAT32 and weight.dtype != torch.float32:
            raise ValueError("FP32 inference requires FP32 weights on the shared model")
        policy = cls.__new__(cls)
        policy._bind_model(model, data_spec=data_spec, input_contract=input_contract, precision=resolved_precision)
        return policy

    def _bind_model(
        self, model: CausalPolicyModel, *, data_spec: DataSpec, input_contract: ModelInputContract, precision: str,
    ) -> None:
        self._model = model
        self.data_spec = data_spec
        self.input_contract = input_contract
        self.model_config = model.config
        self.input_device = model.output_head.weight.device
        self.precision = precision

    def raw_logits(
        self,
        batch: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        """返回模型设备上的 [batch, action] FP32 分数，列顺序见 data_spec.action_keys。"""
        if self._model.training:
            raise RuntimeError("policy inference requires a model in evaluation mode")
        inputs = {name: batch[name] for name in MODEL_INPUT_NAMES if name in batch}
        with torch.inference_mode(), autocast_context(self.input_device, self.precision):
            inputs = move_batch(inputs, self.input_device, non_blocking=self.input_device.type == "cuda")
            return self._model(inputs)["logits"]
