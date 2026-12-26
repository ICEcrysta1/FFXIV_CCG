"""只读选择已编译且仍匹配源 JSON 的训练文件。"""

from __future__ import annotations

import logging
from itertools import islice
from pathlib import Path

from ccg_contracts.action_space import ActionSpace
from ccg_contracts.policy import PolicyRunConfig, resolve_policy_cache_dir
from ccg_contracts.skill_vocab import SkillVocab
from ccg_kernels.pytorch.precision import load_tensor_dtypes

from ..encoding.normalizer import Normalizer
from .compiled_cache import (
    DEFAULT_CACHE_MAX_SHARDS,
    DEFAULT_CACHE_SHARD_SIZE,
    CompiledShardCache,
    load_compiled_cache_for_source,
)
from .source_selection import (
    RawTrainingPathGroup,
    evenly_spaced_paths,
    select_training_raw_path_groups,
    select_validation_raw_path_groups,
)

logger = logging.getLogger(__name__)


def _cached_groups(
    groups: tuple[RawTrainingPathGroup, ...],
    *,
    job_tag: str,
    int_dtype,
    float_dtype,
    cache_dir: Path,
    shard_size: int,
    max_shards: int,
):
    """只从原始候选定位缓存，每个 manifest 交给统一读取入口校验一次。"""
    normalizer = Normalizer()
    normalizer.ensure_job_resources(job_tag)
    action_space = ActionSpace.from_job_tag(job_tag)
    skill_vocab = SkillVocab.build_from_job_tag(job_tag)
    shard_cache = CompiledShardCache(max_shards)

    def valid(source: Path) -> bool:
        cached = load_compiled_cache_for_source(
            source, cache_dir=cache_dir, shard_cache=shard_cache,
            int_dtype=int_dtype, float_dtype=float_dtype, normalizer=normalizer, shard_size=shard_size,
            expected_action_space=action_space, expected_skill_vocab=skill_vocab,
        )
        return cached is not None and cached.num_samples > 0 and cached.job_tag == job_tag

    for group in groups:
        yield group, filter(valid, group.candidates)


def load_training_sources(config: PolicyRunConfig) -> list[Path]:
    """只读选择已编译的训练文件；转换必须由独立入口先完成。"""
    if config.job_tag is None:
        raise ValueError("training job_tag is required for compiled cache loading")

    precision = load_tensor_dtypes()
    return select_prepared_training_sources(
        config.raw_data_dir,
        max_files=config.max_files,
        job_tag=config.job_tag,
        int_dtype=precision.int_dtype,
        float_dtype=precision.float_dtype,
        cache_dir=resolve_policy_cache_dir(config.job_tag),
        shard_size=config.compiled_cache_shard_size,
        max_shards=config.compiled_cache_max_shards,
    )


def select_prepared_training_sources(
    data_dir: Path,
    *,
    max_files: int | None,
    job_tag: str,
    int_dtype,
    float_dtype,
    cache_dir: Path,
    shard_size: int = DEFAULT_CACHE_SHARD_SIZE,
    max_shards: int = DEFAULT_CACHE_MAX_SHARDS,
) -> list[Path]:
    """按转换时的副本配额和补位顺序选源，但绝不编译或写入缓存。"""
    groups = select_training_raw_path_groups(data_dir, max_files)
    if not groups:
        raise FileNotFoundError(f"没有训练 JSON：{data_dir}")
    selected: list[Path] = []
    missing: list[str] = []
    for group, candidates in _cached_groups(
        groups, job_tag=job_tag, int_dtype=int_dtype, float_dtype=float_dtype,
        cache_dir=cache_dir, shard_size=shard_size, max_shards=max_shards,
    ):
        cached_paths = list(islice(candidates, group.target_count))
        selected.extend(cached_paths)
        if len(cached_paths) < group.target_count:
            missing.append(f"{group.directory_name}: {len(cached_paths)}/{group.target_count}")
    if missing:
        raise FileNotFoundError(
            "训练缓存缺失或已过期（" + ", ".join(missing)
            + "）；请先运行训练文件转换：./ffxiv_ccg.sh --action convert"
        )
    return selected


def select_prepared_validation_sources(
    cache_dir: Path,
    *,
    data_dir: Path,
    max_files: int,
    job_tag: str,
    int_dtype,
    float_dtype,
    shard_size: int = DEFAULT_CACHE_SHARD_SIZE,
    max_shards: int = DEFAULT_CACHE_MAX_SHARDS,
) -> list[Path]:
    """按各副本固定配额读取 `.cache/VAL/<副本>` 的有效 PT；不足即报错。"""
    groups = select_validation_raw_path_groups(data_dir, max_files)
    validation_root = Path(cache_dir) / "VAL"
    if not validation_root.is_dir():
        raise FileNotFoundError(f"没有验证缓存目录：{validation_root}")
    selected: list[Path] = []
    shortages: list[str] = []
    for group, candidates in _cached_groups(
        groups, job_tag=job_tag, int_dtype=int_dtype, float_dtype=float_dtype,
        cache_dir=cache_dir, shard_size=shard_size, max_shards=max_shards,
    ):
        valid = list(candidates)
        if len(valid) < group.target_count:
            shortages.append(f"{group.directory_name}: {len(valid)}/{group.target_count}")
            continue
        selected.extend(evenly_spaced_paths(valid, group.target_count))
    if shortages:
        raise FileNotFoundError(
            f"验证副本缓存不足：{validation_root} " + ", ".join(shortages)
            + "；请先转换对应副本的 raw/VAL 日志"
        )
    logger.info(
        "验证缓存按副本选择：%s",
        ", ".join(f"{group.directory_name}={group.target_count}" for group in groups),
    )
    return selected
