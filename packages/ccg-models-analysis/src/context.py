"""加载分析用模型、输入契约和数据集，按样本顺序提供批次。"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ccg_config.policy import validate_policy_model_variant
from ccg_config.project import (
    resolve_env_path,
    resolve_project_job_tag,
)
from ccg_config.repetition import repetition_config_from_checkpoint
from ccg_contracts.action_space import ActionSpace
from ccg_contracts.data_spec import DataSpec
from ccg_contracts.skill_vocab import SkillVocab
from ccg_data.cache.scene_source import find_prepared_scene_source
from ccg_data.collator import TrainingCollator
from ccg_data.dataset import TrainingDataset
from ccg_data.encoding.context_encoding import ContextEncoder
from ccg_data.encoding.normalizer import Normalizer
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.execution import autocast_context, move_batch
from ccg_kernels.pytorch.precision import (
    checkpoint_parameter_dtype,
    load_tensor_dtypes,
    model_dtype,
)
from ccg_kernels.pytorch.serialization import safe_torch_load
from ccg_models.input_contract import ModelInputContract

from common.policy.model import CausalPolicyModel

logger = logging.getLogger(__name__)
MODEL_ANALYSIS_SCENE_JSON_ENV = "MODEL_ANALYSIS_SCENE_JSON"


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
        return self.context_encoder.encode(move_batch(batch, self.device))

    def autocast(self):
        """按模型 YAML 的 precision 控制前向计算。"""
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
    model_variant: str,
    source_path: Path | None,
    raw_root: Path,
    cache_dir: Path,
    max_history: int | None,
    cache_shard_size: int,
    cache_max_shards: int,
    output_dir: Path,
    device_name: str,
    precision: str,
) -> ModelAnalysisContext:
    """同训练计算精度时恢复参数精度；覆盖计算精度时同步转换参数。"""
    checkpoint_path = Path(checkpoint_path)
    device = _resolve_device(device_name)
    if precision != "float32" and device.type != "cuda":
        raise RuntimeError(f"model analysis precision {precision} requires CUDA")
    checkpoint = safe_torch_load(checkpoint_path)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"checkpoint must be a mapping: {checkpoint_path}")
    validate_policy_model_variant(checkpoint, model_variant, artifact_name="checkpoint")
    # 先拒绝旧输入契约，避免在旧 DataSpec 字段上变成不明确的 KeyError。
    model_config = CausalPolicyModel.checkpoint_model_config(checkpoint)
    data_spec = DataSpec.from_dict(checkpoint["data_spec"])
    input_contract = ModelInputContract.from_checkpoint(checkpoint)
    input_contract.assert_matches_data_spec(data_spec)
    parameter_dtype = model_dtype(precision)
    saved_parameter_dtype = checkpoint_parameter_dtype(checkpoint)
    # 分析沿用训练计算精度时才恢复保存的参数精度。
    if saved_parameter_dtype is not None and checkpoint.get("training_precision", precision) == precision:
        parameter_dtype = saved_parameter_dtype
    job_tag = resolve_project_job_tag()
    if job_tag != data_spec.job_tag:
        raise ValueError(
            f"configured job_tag {job_tag!r} does not match checkpoint job_tag {data_spec.job_tag!r}"
        )
    vocab = input_contract.create_skill_vocab()
    normalizer = input_contract.create_normalizer()
    embedding = checkpoint["model_state_dict"].get("input_encoder.skill_embed.weight")
    if not isinstance(embedding, torch.Tensor) or embedding.ndim != 2:
        raise ValueError("checkpoint missing skill embedding weight")
    input_contract.assert_matches_embedding(int(embedding.shape[0]))
    action_space = ActionSpace.from_data_spec(data_spec)
    source_path = _resolve_analysis_source(
        source_path, raw_root=raw_root, cache_dir=cache_dir,
        job_tag=job_tag, cache_shard_size=cache_shard_size,
        expected_action_space=action_space,
        normalizer=normalizer, skill_vocab=vocab,
    )
    repetition_config = repetition_config_from_checkpoint(checkpoint)
    model = CausalPolicyModel(
        data_spec,
        model_config,
        vocab_size=vocab.size(),
        repetition=repetition_config,
    )
    model.to(device=device)
    # 输入投影与 HC 保留 FP32，主干与输出头继续使用既有参数精度。
    model.set_compute_dtype(parameter_dtype)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    del checkpoint
    dataset = _load_analysis_dataset(
        source_path=source_path,
        cache_dir=cache_dir,
        context_capacity=model_config.context_capacity,
        max_history=max_history,
        history_reset_keep=model_config.history_reset_keep,
        cache_shard_size=cache_shard_size,
        cache_max_shards=cache_max_shards,
        job_tag=job_tag,
        skill_vocab=vocab,
        normalizer=normalizer,
        expected_action_space=action_space,
    )
    if len(dataset) == 0:
        raise ValueError("dataset is empty, cannot load model analysis context")
    dataset_spec = DataSpec.from_dataset(dataset)
    data_spec.assert_compatible_with(dataset_spec)
    input_contract.schema.assert_compatible_with(dataset.schema)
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




def _resolve_analysis_source(
    explicit: Path | None, *, raw_root: Path, cache_dir: Path,
    job_tag: str, cache_shard_size: int,
    expected_action_space: ActionSpace,
    normalizer: Normalizer,
    skill_vocab: SkillVocab,
) -> Path:
    """显式参数优先，其次分析专用环境变量，最后选择已有缓存。"""
    path = resolve_env_path(MODEL_ANALYSIS_SCENE_JSON_ENV, explicit=explicit)
    if path is not None:
        return path
    return find_prepared_scene_source(
        raw_root, cache_dir=cache_dir, job_tag=job_tag,
        cache_shard_size=cache_shard_size,
        expected_action_space=expected_action_space,
        normalizer=normalizer, expected_skill_vocab=skill_vocab,
    )


def _load_analysis_dataset(
    *,
    source_path: Path,
    cache_dir: Path,
    max_history: int | None,
    context_capacity: int,
    history_reset_keep: int,
    cache_shard_size: int,
    cache_max_shards: int,
    job_tag: str,
    skill_vocab: SkillVocab,
    normalizer: Normalizer,
    expected_action_space: ActionSpace,
) -> TrainingDataset:
    """读取分析缓存，缺失或过期时补编译后重试。"""
    precision = load_tensor_dtypes()
    cache_options = {
        "job_tag": job_tag,
        "normalizer": normalizer,
        "expected_action_space": expected_action_space,
        "int_dtype": precision.int_dtype,
        "float_dtype": precision.float_dtype,
        "cache_dir": cache_dir,
    }

    def load():
        return TrainingDataset(
            [source_path], skill_vocab=skill_vocab, max_history=max_history,
            context_capacity=context_capacity, history_reset_keep=history_reset_keep,
            compiled_cache_shard_size=cache_shard_size, compiled_cache_max_shards=cache_max_shards,
            **cache_options,
        )

    try:
        return load()
    except FileNotFoundError:
        from ccg_fflogs_convert.cache.compiler import (
            precompile_raw_training_caches,
        )

        logger.info("模型分析缓存缺失或过期，补编译 %s", source_path)
        if not precompile_raw_training_caches(
            [source_path], expected_skill_vocab=skill_vocab, shard_size=cache_shard_size,
            max_shards=cache_max_shards, **cache_options,
        ):
            raise RuntimeError(f"failed to compile cache for raw source: {source_path}") from None
        return load()


def _resolve_device(device_name: str) -> torch.device:
    if device_name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if device_name == "cuda":
        return torch.device("cpu")
    return torch.device(device_name)
