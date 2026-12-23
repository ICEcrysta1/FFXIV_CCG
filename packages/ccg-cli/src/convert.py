"""按转换命令的参数和模型配置编译 FFLogs 缓存。"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ccg_fflogs_convert.cache.cache_compile import (
    precompile_raw_training_caches,
    prepare_training_and_validation_caches,
)
from ccg_fflogs_convert.config.constants import DEFAULT_DOWNTIME_GAP_SECONDS
from ccg_runtime.inprocess_backend import MAX_QUEUE_CAPACITY
from ccg_runtime.json_io import is_json_file

from common.configuration.environment import resolve_positive_worker_count
from common.data.layout import find_dataset_json_files
from common.game.config import PROJECT_ROOT
from common.policy.config import (
    resolve_policy_cache_dir,
    resolve_policy_model_config_path,
    resolve_policy_model_job_tag,
)
from common.policy.data import Normalizer
from common.pytorch.precision import load_precision_config
from training.config import load_run_config

logger = logging.getLogger(__name__)


def run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """按配置选择训练与验证文件，或直接编译指定输入。"""
    by_quota = not args.inputs and args.source is None and args.encounter is None
    if args.max_files is not None:
        if args.max_files < 1:
            parser.error("--max-files 必须为正整数")
        if not by_quota:
            parser.error("--max-files 仅适用于按训练配额转换")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    downtime_gap = DEFAULT_DOWNTIME_GAP_SECONDS if args.downtime_gap is None else args.downtime_gap
    model_config_path = resolve_policy_model_config_path()
    run_config = load_run_config(model_config_path)
    configured_job_tag = resolve_policy_model_job_tag(model_config_path)
    resolved_job_tag = configured_job_tag if args.job_tag is None else args.job_tag.strip()
    if configured_job_tag != resolved_job_tag:
        raise ValueError(
            f"job_tag {resolved_job_tag!r} does not match training model job {configured_job_tag!r}"
        )

    raw_root = run_config.raw_data_dir
    cache_dir = (
        args.cache_root.resolve()
        if args.cache_root is not None
        else resolve_policy_cache_dir(resolved_job_tag)
    )
    shard_size = (
        run_config.compiled_cache_shard_size
        if args.shard_size is None
        else int(args.shard_size)
    )
    workers = (
        resolve_positive_worker_count(
            project_root=PROJECT_ROOT, env_name="CONVERT_FFLOGS_WORKERS",
        )
        if args.workers is None else int(args.workers)
    )
    if not 1 <= workers <= MAX_QUEUE_CAPACITY:
        parameter = "CONVERT_FFLOGS_WORKERS" if args.workers is None else "--workers"
        parser.error(f"{parameter} must be between 1 and {MAX_QUEUE_CAPACITY}")
    precision = load_precision_config()
    if by_quota:
        valid_paths, validation_paths = prepare_training_and_validation_caches(
            raw_root,
            max_files=run_config.max_files if args.max_files is None else args.max_files,
            validation_files=run_config.validation_files,
            job_tag=resolved_job_tag,
            int_dtype=precision.resolve_int_dtype(),
            float_dtype=precision.resolve_float_dtype(),
            cache_dir=cache_dir,
            shard_size=shard_size,
            max_workers=workers,
            max_shards=run_config.compiled_cache_max_shards,
            downtime_gap_seconds=downtime_gap,
        )
        if not valid_paths:
            raise FileNotFoundError(f"没有找到可编译的训练 JSON：{raw_root}")
        logger.info("训练文件转换完成: %d 个文件 -> %s", len(valid_paths), cache_dir)
        logger.info("验证文件转换完成: %d 个文件 -> %s", len(validation_paths), cache_dir / "VAL")
        return

    input_paths = _resolve_input_files(args.inputs or [raw_root])
    if not input_paths:
        raise FileNotFoundError(f"没有找到 FFLogs JSON 输入文件: {raw_root}")
    valid_paths = precompile_raw_training_caches(
        input_paths,
        job_tag=resolved_job_tag,
        source=args.source,
        encounter=args.encounter,
        downtime_gap_seconds=downtime_gap,
        normalizer=Normalizer(),
        int_dtype=precision.resolve_int_dtype(),
        float_dtype=precision.resolve_float_dtype(),
        cache_dir=cache_dir,
        shard_size=shard_size,
        max_workers=workers,
        max_shards=run_config.compiled_cache_max_shards,
    )
    if not valid_paths:
        raise RuntimeError(f"{len(input_paths)} 份 FFLogs JSON 均未编译成功")
    logger.info("FFLogs JSON 编译完成: %d 个文件 -> %s", len(valid_paths), cache_dir)


def _resolve_input_files(inputs: list[str | Path]) -> list[Path]:
    files: list[Path] = []
    for raw_input in inputs:
        path = Path(raw_input).resolve()
        if path.is_file():
            if is_json_file(path):
                files.append(path)
            continue
        if path.is_dir():
            files.extend(find_dataset_json_files(path))
            continue
        raise FileNotFoundError(f"FFLogs JSON input not found: {path}")
    return sorted(set(files), key=lambda item: str(item).casefold())
