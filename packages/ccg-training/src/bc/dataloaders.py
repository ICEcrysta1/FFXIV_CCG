"""训练数据集、采样器和 DataLoader 构造。"""

from __future__ import annotations

import logging
from pathlib import Path

from ccg_contracts.action_space import ActionSpace
from ccg_contracts.data_spec import DataSpec
from ccg_contracts.policy import resolve_policy_cache_dir
from ccg_contracts.policy_actions import load_skill_values
from ccg_contracts.training import RunConfig
from ccg_data.cache.prepared_sources import select_prepared_validation_sources
from ccg_data.collator import TrainingCollator
from ccg_data.dataset import TrainingDataset
from ccg_data.encoding.normalizer import Normalizer
from ccg_data.oversampling import SequenceOversampler, build_sample_weights
from ccg_data.sampler import build_batch_sampler
from ccg_kernels.pytorch.backend import DataLoader
from ccg_kernels.pytorch.precision import load_tensor_dtypes

logger = logging.getLogger(__name__)


def load_validation_sources(config: RunConfig) -> list[Path]:
    """只从职业 compiled cache 的 VAL 目录选择固定数量的验证文件。"""
    if config.job_tag is None:
        raise ValueError("training job_tag is required for validation cache loading")
    precision = load_tensor_dtypes()
    return select_prepared_validation_sources(
        resolve_policy_cache_dir(config.job_tag),
        data_dir=config.raw_data_dir,
        max_files=config.validation_files,
        job_tag=config.job_tag,
        int_dtype=precision.int_dtype,
        float_dtype=precision.float_dtype,
        shard_size=config.compiled_cache_shard_size,
        max_shards=config.compiled_cache_max_shards,
    )


def build_dataloaders(
    raw_paths: list[Path],
    config: RunConfig,
    *,
    validation_paths: list[Path],
    int_dtype,
    float_dtype,
    cache_dir: Path | None = None,
) -> tuple[DataLoader, DataLoader, TrainingDataset, TrainingDataset]:
    """分别读取训练与 VAL 的 compiled cache，保持两套文件独立。"""
    if not raw_paths:
        raise ValueError("no raw JSON files found")
    if not validation_paths:
        raise ValueError("no VAL compiled caches found")

    normalizer = Normalizer()
    if config.job_tag is not None:
        normalizer.configure_job_resources(config.job_tag)
    train_paths = [Path(path) for path in raw_paths]
    val_paths = [Path(path) for path in validation_paths]
    if set(train_paths) & set(val_paths):
        raise ValueError("training and VAL sources must not overlap")

    mtp_depth = config.mtp.depth if config.mtp.enabled else 0
    train_dataset = _build_dataset(
        train_paths, config, normalizer, int_dtype, float_dtype, cache_dir,
        mtp_depth=mtp_depth,
    )
    val_dataset = _build_dataset(
        val_paths, config, normalizer, int_dtype, float_dtype, cache_dir,
        mtp_depth=mtp_depth,
    )
    DataSpec.from_dataset(train_dataset).assert_compatible_with(DataSpec.from_dataset(val_dataset))

    if config.value_preference.enabled and config.value_preference.loss_weight > 0.0:
        skill_values = load_skill_values(train_dataset.job_tag)
        missing_values = sorted(
            set(train_dataset.action_keys) - set(skill_values)
        )
        if missing_values:
            raise ValueError(
                "job YAML is missing value for output actions: "
                + ", ".join(missing_values)
            )

    train_collator = TrainingCollator(
        plan_packing=config.precision != "float32",
        history_truncation_enabled=config.history_truncation_enabled,
        history_truncation_probability=config.history_truncation_probability,
        history_min_recent=config.history_min_recent,
        require_quality_percentile=config.action_quality_loss.enabled,
        int_dtype=int_dtype,
        float_dtype=float_dtype,
    )
    val_collator = TrainingCollator(
        require_quality_percentile=False,
        int_dtype=int_dtype,
        float_dtype=float_dtype,
    )
    loader_options = _dataloader_options(config)
    sequence_oversampler = SequenceOversampler(config.oversampling) if config.oversampling else None
    sample_weights = build_sample_weights(train_dataset, sequence_oversampler)
    if sample_weights is not None:
        logger.info(
            "职业过采样: weighted_samples=%d expanded_samples=%d original_samples=%d",
            sum(weight > 1 for weight in sample_weights),
            sum(sample_weights),
            len(sample_weights),
        )
    train_batch_sampler = build_batch_sampler(
        train_dataset,
        batch_size=config.batch_size,
        seed=config.seed,
        shuffle=True,
        sample_weights=sample_weights,
        dense_supervision=True,
    )
    val_batch_sampler = build_batch_sampler(
        val_dataset,
        batch_size=config.batch_size,
        seed=config.seed,
        shuffle=False,
    )
    loaders = []
    for dataset, collator, batch_sampler, shuffle in (
        (train_dataset, train_collator, train_batch_sampler, True),
        (val_dataset, val_collator, val_batch_sampler, False),
    ):
        batch_options = (
            {"batch_size": config.batch_size, "shuffle": shuffle}
            if batch_sampler is None
            else {"batch_sampler": batch_sampler}
        )
        loaders.append(DataLoader(
            dataset,
            collate_fn=collator,
            **batch_options,
            **loader_options,
        ))
    train_loader, val_loader = loaders
    logger.info("训练文件: %d，验证文件: %d", len(train_paths), len(val_paths))
    logger.info("训练样本: %d，验证样本: %d", len(train_dataset), len(val_dataset))
    return train_loader, val_loader, train_dataset, val_dataset


def _build_dataset(paths, config, normalizer, int_dtype, float_dtype, cache_dir, *, mtp_depth=0):
    return TrainingDataset(
        paths,
        normalizer=normalizer,
        job_tag=config.job_tag,
        expected_action_space=ActionSpace.from_job_tag(config.job_tag),
        context_capacity=config.model.context_capacity,
        history_reset_keep=config.model.history_reset_keep,
        int_dtype=int_dtype,
        float_dtype=float_dtype,
        cache_dir=cache_dir,
        compiled_cache_shard_size=config.compiled_cache_shard_size,
        compiled_cache_max_shards=config.compiled_cache_max_shards,
        mtp_depth=mtp_depth,
    )


def _dataloader_options(config: RunConfig) -> dict[str, object]:
    options: dict[str, object] = {
        "num_workers": config.num_workers,
        "pin_memory": config.pin_memory,
    }
    if config.num_workers > 0:
        options["prefetch_factor"] = config.prefetch_factor
        options["persistent_workers"] = config.persistent_workers
    return options
