"""加载分析用模型、输入契约和数据集，按样本顺序提供批次。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ccg_config.project import resolve_project_path
from ccg_contracts.action_space import ActionSpace
from ccg_contracts.data_spec import DataSpec
from ccg_contracts.policy import validate_policy_model_variant
from ccg_contracts.repetition import parse_repetition_config
from ccg_contracts.skill_vocab import SkillVocab
from ccg_data.collator import TrainingCollator
from ccg_data.dataset import TrainingDataset
from ccg_data.encoding.context_encoding import ContextEncoder
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.execution import (
    autocast_context,
    move_batch,
    preferred_torch_device,
)
from ccg_kernels.pytorch.precision import load_tensor_dtypes
from ccg_kernels.pytorch.serialization import safe_torch_load
from ccg_models.checkpoint import ModelCheckpoint
from ccg_models.model import CausalPolicyModel
from ccg_models.repetition import prepare_repetition_penalty


@dataclass
class ModelAnalysisContext:
    """所有模型分析输出共享的运行时契约。"""

    checkpoint_path: Path
    source_path: Path
    output_dir: Path
    model: CausalPolicyModel
    dataset: TrainingDataset
    data_spec: DataSpec
    vocab: SkillVocab
    device: torch.device
    precision: str
    context_encoder: ContextEncoder

    def encode_batch(self, batch):
        """在模型外以 FP32 统一编码 raw 输入，再进入激活精度前向。"""
        batch = prepare_repetition_penalty(batch, self.model.repetition)
        return self.context_encoder.encode(move_batch(batch, self.device))

    def autocast(self):
        """按设备实际采用的精度执行前向计算。"""
        return autocast_context(self.device, self.precision)


@dataclass
class AnalysisContext(ModelAnalysisContext):
    """需要逐层 hidden/attention 的完整分析上下文。"""

    layer_vectors: list[np.ndarray]
    token_roles: np.ndarray
    decision_metadata: dict[str, np.ndarray]


def analysis_batches(dataset: TrainingDataset, sample_count: int, batch_size: int):
    """通过 DataLoader 复用训练数据集的分片批量读取，按原顺序分批编码。"""
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, sampler=range(sample_count),
        collate_fn=TrainingCollator(), generator=torch.Generator(),
    )


def load_model_analysis_context(
    *,
    checkpoint_path: Path,
    job_tag: str,
    model_variant: str,
    source_path: Path,
    cache_dir: Path,
    cache_shard_size: int,
    cache_max_shards: int,
    output_dir: Path,
    device_name: str,
    precision: str,
) -> ModelAnalysisContext:
    """用 checkpoint 的输入契约读取已编译的参考战斗。"""
    checkpoint_path = Path(checkpoint_path)
    checkpoint = safe_torch_load(checkpoint_path)
    if not isinstance(checkpoint, Mapping):
        raise TypeError(f"checkpoint must be a mapping: {checkpoint_path}")
    validate_policy_model_variant(checkpoint, model_variant, artifact_name="checkpoint")
    saved = ModelCheckpoint.from_mapping(checkpoint)
    data_spec, input_contract, model_config = saved.data_spec, saved.input_contract, saved.config
    if job_tag != data_spec.job_tag:
        raise ValueError(
            f"configured job_tag {job_tag!r} does not match checkpoint job_tag {data_spec.job_tag!r}"
        )
    vocab = input_contract.create_skill_vocab()
    normalizer = input_contract.create_normalizer()
    source_path = resolve_project_path(source_path)
    repetition = parse_repetition_config(checkpoint["run_config"]["repetition"])
    dtypes = load_tensor_dtypes()
    dataset = TrainingDataset(
        [source_path], job_tag=job_tag, cache_dir=cache_dir,
        expected_action_space=ActionSpace.from_data_spec(data_spec),
        normalizer=normalizer, skill_vocab=vocab, int_dtype=dtypes.int_dtype, float_dtype=dtypes.float_dtype,
        context_capacity=model_config.context_capacity, history_reset_keep=model_config.history_reset_keep,
        compiled_cache_shard_size=cache_shard_size, compiled_cache_max_shards=cache_max_shards,
    )
    if len(dataset) == 0:
        raise ValueError("dataset is empty, cannot load model analysis context")
    data_spec.assert_compatible_with(DataSpec.from_dataset(dataset))
    input_contract.schema.assert_compatible_with(dataset.schema)
    device = preferred_torch_device() if device_name in ("auto", "cuda") else torch.device(device_name)
    model, precision = saved.load_model(
        device=device, precision=precision, repetition=repetition,
    )
    device = model.output_head.weight.device
    del checkpoint, saved
    output_dir.mkdir(parents=True, exist_ok=True)
    return ModelAnalysisContext(
        checkpoint_path=checkpoint_path,
        source_path=source_path,
        output_dir=output_dir,
        model=model,
        dataset=dataset,
        data_spec=data_spec,
        vocab=vocab,
        device=device,
        precision=precision,
        context_encoder=ContextEncoder(normalizer, input_contract.schema,
                                       layout=input_contract.schema.state_layout(data_spec.action_keys)).to(device=device),
    )
