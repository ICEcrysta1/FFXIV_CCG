"""训练数据集、采样器和 DataLoader 构造。"""

from __future__ import annotations

import logging
from pathlib import Path

from ccg_contracts.action_space import ActionSpace
from ccg_contracts.policy import resolve_policy_cache_dir
from ccg_contracts.training import RunConfig
from ccg_data.collator import TrainingCollator
from ccg_data.dataset import TrainingDataset
from ccg_data.encoding.normalizer import Normalizer
from ccg_data.sampler import WindowBatchSampler
from ccg_kernels.pytorch.backend import DataLoader
from ccg_runtime.data.layout import is_validation_path

logger = logging.getLogger(__name__)


def build_dataloader(
    raw_paths: list[Path] | None,
    config: RunConfig,
    *,
    int_dtype,
    float_dtype,
    cache_dir: Path | None = None,
) -> tuple[DataLoader, TrainingDataset]:
    if raw_paths == []:
        raise ValueError("no raw JSON files found")

    train_paths = []
    for source in map(Path, raw_paths or ()):
        path = source.resolve()
        if is_validation_path(source.absolute()) or is_validation_path(path):
            raise ValueError(f"训练不能使用 VAL 对照数据：{source}")
        train_paths.append(path)

    action_space, skill_vocab = ActionSpace.from_job_tag_with_vocab(config.job_tag)
    dataset = TrainingDataset(
        config.raw_data_dir if raw_paths is None else train_paths,
        max_files=config.max_files,
        normalizer=Normalizer(),
        job_tag=config.job_tag,
        expected_action_space=action_space,
        skill_vocab=skill_vocab,
        context_capacity=config.model.context_capacity,
        history_reset_keep=config.model.history_reset_keep,
        int_dtype=int_dtype,
        float_dtype=float_dtype,
        cache_dir=cache_dir if cache_dir is not None else resolve_policy_cache_dir(config.job_tag),
        compiled_cache_shard_size=config.compiled_cache_shard_size,
        compiled_cache_max_shards=config.compiled_cache_max_shards,
        mtp_depth=config.mtp.depth if config.mtp.enabled else 0,
    )

    collator = TrainingCollator(
        plan_packing=config.precision != "float32",
        history_truncation_enabled=config.history_truncation_enabled,
        history_truncation_probability=config.history_truncation_probability,
        history_min_recent=config.history_min_recent,
    )
    windows = dataset.supervision_windows()
    batch_sampler = WindowBatchSampler(windows, batch_size=config.batch_size, seed=config.seed)
    loader = DataLoader(
        dataset, collate_fn=collator, batch_sampler=batch_sampler, **_dataloader_options(config),
    )
    logger.info("训练文件: %d，样本: %d", len(windows), len(dataset))
    return loader, dataset


def _dataloader_options(config: RunConfig) -> dict[str, object]:
    options: dict[str, object] = {
        "num_workers": config.num_workers,
        "pin_memory": config.pin_memory,
    }
    if config.num_workers > 0:
        options["prefetch_factor"] = config.prefetch_factor
        options["persistent_workers"] = config.persistent_workers
    return options
