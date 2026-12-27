"""加载策略模型并执行调用方准备好的张量 batch。"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

from ccg_contracts.context_fields import MODEL_INPUT_NAMES
from ccg_contracts.precision import PRECISION_FLOAT32, require_model_precision
from ccg_kernels.kv_cache.prefix import KVCacheSlot, TransformerKVCache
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


@dataclass(eq=False)
class InferenceTrajectory:
    """调用方持有的轨迹标识，缓存状态由创建它的推理实例维护。"""

    _owner: object
    _slot: KVCacheSlot = field(default_factory=KVCacheSlot)
    _generation: int = -1
    _stream: torch.cuda.Stream | None = None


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
        policy._bind_model(
            model, data_spec=data_spec, input_contract=input_contract, precision=resolved_precision, borrowed=True,
        )
        return policy

    def _bind_model(
        self,
        model: CausalPolicyModel,
        *,
        data_spec: DataSpec,
        input_contract: ModelInputContract,
        precision: str,
        borrowed: bool = False,
    ) -> None:
        self._model = model
        self.data_spec = data_spec
        self.input_contract = input_contract
        self.model_config = model.config
        self.input_device = model.output_head.weight.device
        self.precision = precision
        self._borrowed = borrowed
        self._weights: tuple[tuple[torch.Tensor, int], ...] = ()
        self._generation = 0
        self._cache_owner = object()
        self._cache_lock = Lock()

    def new_trajectory(self) -> InferenceTrajectory:
        """为一条新轨迹分配独立的 KV 槽位。"""
        return InferenceTrajectory(self._cache_owner)

    def _refresh_weight_generation(self) -> None:
        if not self._borrowed:
            return
        tensors = tuple(chain(self._model.parameters(), self._model.buffers()))
        if any(tensor.is_inference() for tensor in tensors):
            # 无版本计数的借用权重不能验证是否仍与上一轮缓存一致。
            self._generation += 1
            return
        weights = tuple((tensor, tensor._version) for tensor in tensors)
        if len(weights) != len(self._weights) or any(
            tensor is not previous or version != saved_version
            for (tensor, version), (previous, saved_version) in zip(weights, self._weights, strict=True)
        ):
            self._generation += 1
            self._weights = weights

    def raw_logits(
        self,
        batch: Mapping[str, torch.Tensor],
        *,
        trajectories: Sequence[InferenceTrajectory] | None = None,
    ) -> torch.Tensor:
        """返回模型设备上的 FP32 动作分数，按批次行对应的轨迹复用 KV。"""
        if self._model.training:
            raise RuntimeError("policy inference requires a model in evaluation mode")
        inputs = {name: batch[name] for name in MODEL_INPUT_NAMES if name in batch}
        with torch.inference_mode(), autocast_context(self.input_device, self.precision):
            inputs = move_batch(inputs, self.input_device, non_blocking=self.input_device.type == "cuda")
            if trajectories is None:
                return self._model(inputs)["logits"]
            if len(trajectories) != inputs["history_mask"].shape[0] or len(set(trajectories)) != len(trajectories):
                raise ValueError("provide one distinct inference trajectory per batch row")
            if any(trajectory._owner is not self._cache_owner for trajectory in trajectories):
                raise ValueError("inference trajectory belongs to another policy instance")

            with self._cache_lock:
                self._refresh_weight_generation()
                stream = torch.cuda.current_stream(self.input_device) if self.input_device.type == "cuda" else None
                slots = []
                for trajectory in trajectories:
                    if trajectory._generation != self._generation or trajectory._stream != stream:
                        trajectory._slot.batch = None
                    slots.append(trajectory._slot)
                result = self._model(inputs, kv_cache=TransformerKVCache.from_slots(slots))
                for row, trajectory in enumerate(trajectories):
                    trajectory._slot.batch = result["kv_cache"]
                    trajectory._slot.row = row
                    trajectory._generation = self._generation
                    trajectory._stream = stream
                return result["logits"]
