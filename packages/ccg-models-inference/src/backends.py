"""加载策略模型并执行调用方准备好的张量 batch。"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

from ccg_contracts.context_fields import MODEL_INPUT_NAMES
from ccg_contracts.precision import (
    PRECISION_BF16,
    PRECISION_FLOAT32,
    require_model_precision,
)
from ccg_contracts.repetition import repetition_config_from_checkpoint
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.execution import autocast_context, move_batch
from ccg_kernels.pytorch.serialization import safe_torch_load
from ccg_models.checkpoint import ModelCheckpoint
from ccg_models.precision import checkpoint_parameter_dtype

logger = logging.getLogger(__name__)
_CPU_DEVICE = torch.device("cpu")


def load_backend(model: str | Path) -> _PolicyBackend:
    """加载调用方指定的 PyTorch checkpoint。"""
    return _PolicyBackend(Path(model).expanduser().resolve(strict=True))


class _PolicyBackend:
    """加载 checkpoint 并按设备能力执行策略前向。"""

    def __init__(self, checkpoint_path: Path):
        self.source_path = checkpoint_path
        checkpoint = safe_torch_load(self.source_path)
        if not isinstance(checkpoint, Mapping):
            raise TypeError("model checkpoint must be a mapping")
        saved = ModelCheckpoint.from_mapping(checkpoint)
        self.data_spec = saved.data_spec
        self.input_contract = saved.input_contract
        self.model_config = saved.config
        self.repetition = repetition_config_from_checkpoint(checkpoint)

        trained_precision = require_model_precision(
            checkpoint.get("training_precision", PRECISION_FLOAT32),
            field_name="checkpoint training_precision",
        )
        self.input_device = _preferred_torch_device()
        self.precision = trained_precision if self.input_device.type == "cuda" else PRECISION_FLOAT32
        if self.precision == PRECISION_BF16 and not torch.cuda.is_bf16_supported():
            self.precision = PRECISION_FLOAT32
        dtype = checkpoint_parameter_dtype(
            checkpoint,
            precision=self.precision,
            use_saved=self.input_device.type == "cuda" and self.precision == trained_precision,
        )
        if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            dtype = torch.float32
        self._model = saved.load_model(parameter_dtype=dtype)
        try:
            self._model.to(device=self.input_device)
        except torch.cuda.OutOfMemoryError:
            if self.input_device.type != "cuda":
                raise
            logger.warning("模型无法装入 CUDA 显存，改用 CPU")
            self.input_device = _CPU_DEVICE
            self.precision = PRECISION_FLOAT32
            self._model = saved.load_model(parameter_dtype=torch.float32)

    def raw_logits(
        self,
        batch: Mapping[str, object],
        action_keys: Sequence[str],
    ) -> torch.Tensor:
        """返回动作掩码和重复惩罚前的 [batch, action] 分数。"""
        if tuple(action_keys) != self.data_spec.action_keys:
            raise ValueError("action order differs from policy DataSpec")
        scene = _require_tensor(batch, "scene_mask")
        history = _require_tensor(batch, "history_mask")
        deaths = _require_tensor(batch, "history_dead_mask")
        if any(mask.ndim != 2 or mask.dtype != torch.bool for mask in (scene, history, deaths)):
            raise ValueError("context masks must be rank-2 boolean tensors")
        capacity = self.model_config.context_capacity
        physical_width = scene.shape[1] + 2 * history.shape[1] + deaths.shape[1] + 1
        if physical_width > capacity:
            visible = scene.sum(dim=1) + 2 * history.sum(dim=1) + deaths.sum(dim=1) + 1
            if bool((visible > capacity).any()):
                raise ValueError(f"caller context exceeds model capacity {capacity}")
        with torch.inference_mode(), autocast_context(self.input_device, self.precision):
            inputs = move_batch(
                {name: _require_tensor(batch, name) for name in MODEL_INPUT_NAMES},
                self.input_device,
                non_blocking=True,
            )
            return self._model(inputs)["logits"].float()


def _require_tensor(batch: Mapping[str, object], name: str) -> torch.Tensor:
    value = batch.get(name)
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"batch missing tensor {name}")
    return value


def _preferred_torch_device() -> torch.device:
    if torch.cuda.is_available():
        try:
            torch.empty(0, device="cuda")
        except RuntimeError:
            logger.warning("CUDA 设备无法初始化，改用 CPU", exc_info=True)
        else:
            return torch.device("cuda")
    return _CPU_DEVICE
