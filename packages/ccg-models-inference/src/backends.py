"""加载策略模型并执行调用方准备好的张量 batch。"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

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

logger = logging.getLogger(__name__)


def load_backend(model: str | Path) -> _PolicyBackend:
    """加载调用方指定的 PyTorch checkpoint。"""
    return _PolicyBackend(Path(model).expanduser().resolve(strict=True))


class _PolicyBackend:
    """加载 checkpoint 并按设备能力执行策略前向。"""

    def __init__(self, checkpoint_path: Path):
        checkpoint = safe_torch_load(checkpoint_path)
        if not isinstance(checkpoint, Mapping):
            raise TypeError("model checkpoint must be a mapping")
        saved = ModelCheckpoint.from_mapping(checkpoint)
        self.data_spec = saved.data_spec
        self.input_contract = saved.input_contract
        self.model_config = saved.config

        trained_precision = require_model_precision(
            checkpoint.get("training_precision", PRECISION_FLOAT32),
            field_name="checkpoint training_precision",
        )
        self.input_device = preferred_torch_device()
        self.precision = inference_precision(self.input_device, trained_precision)
        dtype = checkpoint_parameter_dtype(checkpoint, precision=self.precision)
        model = saved.load_model(parameter_dtype=dtype)
        if self.input_device.type == "cuda":
            try:
                model.to(device=self.input_device)
            except torch.cuda.OutOfMemoryError:
                logger.warning("模型无法装入 CUDA 显存，改用 CPU")
                self.input_device = torch.device("cpu")
                self.precision = PRECISION_FLOAT32
            if self.input_device.type == "cpu":
                # CUDA 搬运可能已经修改部分参数，重新使用原始权重。
                del model
                model = saved.load_model(parameter_dtype=torch.float32)
        self._model = model

    def raw_logits(
        self,
        batch: Mapping[str, torch.Tensor],
        action_keys: Sequence[str],
    ) -> torch.Tensor:
        """接收符合输入契约的张量，返回动作后处理前的 FP32 分数。"""
        if tuple(action_keys) != self.data_spec.action_keys:
            raise ValueError("action order differs from policy DataSpec")
        inputs = {name: batch[name] for name in MODEL_INPUT_NAMES if name in batch}
        with torch.inference_mode(), autocast_context(self.input_device, self.precision):
            inputs = move_batch(inputs, self.input_device, non_blocking=self.input_device.type == "cuda")
            return self._model(inputs)["logits"]
