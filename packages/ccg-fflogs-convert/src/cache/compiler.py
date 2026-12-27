"""raw JSON 到最终 compiled cache 的编译编排。"""

from __future__ import annotations

import logging
import os
from concurrent.futures import FIRST_COMPLETED, wait
from contextlib import nullcontext
from functools import partial
from itertools import islice
from pathlib import Path

from ccg_contracts.action_space import ActionSpace
from ccg_contracts.skill_vocab import SkillVocab
from ccg_data.cache.compiled_cache import (
    DEFAULT_CACHE_MAX_SHARDS,
    DEFAULT_CACHE_SHARD_SIZE,
    CompiledShardCache,
    build_cache_signature,
    cache_path_for_source,
)
from ccg_data.cache.source_selection import (
    RawTrainingPathGroup,
    select_training_raw_path_groups,
    select_validation_raw_path_groups,
)
from ccg_data.encoding.normalizer import Normalizer
from ccg_fflogs_convert.config import DEFAULT_DOWNTIME_GAP_SECONDS
from ccg_runtime.data.file_inventory import FileInventory
from ccg_runtime.engine.backend import MAX_QUEUE_CAPACITY, InProcessEngine

from ..source.ranking import source_ranking
from ..source.raw_file import convert_raw_file
from ..source.reader import TrainingSourceReader
from ..training.history_bank import build_history_bank
from ..training.sample_builder import TrainingSampleBuilder
from .config_dependencies import build_conversion_config_dependencies
from .inventory import ConversionCacheInventory
from .process_pool import ProcessCompilePool
from .writer import write_compiled_cache_stream

logger = logging.getLogger(__name__)


def prepare_training_and_validation_caches(
    data_dir: Path,
    *,
    max_files: int | None,
    validation_files: int,
    job_tag: str,
    int_dtype,
    float_dtype,
    cache_dir: Path | None,
    shard_size: int = DEFAULT_CACHE_SHARD_SIZE,
    max_workers: int = 1,
    max_shards: int = DEFAULT_CACHE_MAX_SHARDS,
    downtime_gap_seconds: float = DEFAULT_DOWNTIME_GAP_SECONDS,
) -> tuple[list[Path], list[Path]]:
    """训练档位与 VAL 副本共同编译，所有组补位结束后统一检查缺额。"""
    training_groups = select_training_raw_path_groups(data_dir, max_files)
    try:
        validation_groups = select_validation_raw_path_groups(data_dir, validation_files)
    except FileNotFoundError:
        # 尚无 VAL 副本目录时，也要先完成训练档位的转换与缺额统计。
        validation_groups = (RawTrainingPathGroup("VAL", validation_files, ()),)
    groups = training_groups + validation_groups
    valid = _compile_groups(
        groups, job_tag=job_tag, normalizer=Normalizer(),
        downtime_gap_seconds=downtime_gap_seconds,
        int_dtype=int_dtype, float_dtype=float_dtype, cache_dir=cache_dir,
        shard_size=shard_size, max_workers=max_workers, max_shards=max_shards,
    )
    valid_paths: list[Path] = []
    shortages: list[str] = []
    for group in groups:
        group_valid_paths = group.select(valid.__contains__)
        valid_paths.extend(group_valid_paths)
        if len(group_valid_paths) < group.target_count:
            shortage = group.target_count - len(group_valid_paths)
            shortages.append(
                f"{group.directory_name}: required={group.target_count} "
                f"valid={len(group_valid_paths)} missing={shortage}"
            )

    if shortages:
        raise ValueError(
            "JSON compiled cache quotas could not be filled: "
            + "; ".join(shortages)
        )
    split = sum(group.target_count for group in training_groups)
    return valid_paths[:split], valid_paths[split:]


def precompile_raw_training_caches(
    raw_paths: list[Path],
    *,
    job_tag: str,
    source: int | None = None,
    encounter: str | None = None,
    downtime_gap_seconds: float = DEFAULT_DOWNTIME_GAP_SECONDS,
    normalizer: Normalizer,
    expected_action_space: ActionSpace | None = None,
    expected_skill_vocab: SkillVocab | None = None,
    int_dtype,
    float_dtype,
    cache_dir: Path | None,
    shard_size: int = DEFAULT_CACHE_SHARD_SIZE,
    max_workers: int = 1,
    max_shards: int = DEFAULT_CACHE_MAX_SHARDS,
    engine: InProcessEngine | None = None,
) -> list[Path]:
    """转换检查当前配置；完整模型契约读取沿用原缓存，缺失时才加载转换配置。"""
    if cache_dir is None or not raw_paths:
        return []
    paths = tuple(dict.fromkeys(Path(path).resolve() for path in raw_paths))
    valid = _compile_groups(
        (RawTrainingPathGroup("raw", len(paths), paths),),
        job_tag=job_tag, source=source, encounter=encounter,
        downtime_gap_seconds=downtime_gap_seconds, normalizer=normalizer,
        expected_action_space=expected_action_space, expected_skill_vocab=expected_skill_vocab,
        int_dtype=int_dtype, float_dtype=float_dtype, cache_dir=cache_dir,
        shard_size=shard_size, max_workers=max_workers, max_shards=max_shards, engine=engine,
    )
    return sorted((path for path in paths if path in valid), key=lambda path: str(path).casefold())


def _compile_groups(
    groups: tuple[RawTrainingPathGroup, ...],
    *,
    job_tag: str,
    normalizer: Normalizer,
    downtime_gap_seconds: float,
    int_dtype,
    float_dtype,
    cache_dir: Path | None,
    shard_size: int,
    max_workers: int,
    max_shards: int,
    source: int | None = None,
    encounter: str | None = None,
    expected_action_space: ActionSpace | None = None,
    expected_skill_vocab: SkillVocab | None = None,
    engine: InProcessEngine | None = None,
) -> set[Path]:
    """一次预检所有组，缺额仅从同组未尝试的候选补编译。"""
    if cache_dir is None:
        raise ValueError("compiled cache directory is required for training selection")
    if (
        isinstance(max_workers, bool) or not isinstance(max_workers, int)
        or not 1 <= max_workers <= MAX_QUEUE_CAPACITY
    ):
        raise ValueError(f"compiled cache workers must be an integer between 1 and {MAX_QUEUE_CAPACITY}")
    if engine is not None and engine.job_tag != job_tag:
        raise ValueError("cache compilation job must match the shared engine")

    load_dependencies = partial(
        build_conversion_config_dependencies, job_tag, source=source, encounter=encounter,
        downtime_gap_seconds=downtime_gap_seconds,
    )
    current = None
    config_dependencies = None
    if expected_action_space is None or expected_skill_vocab is None:
        current = ActionSpace.from_job_tag_with_vocab(job_tag)
        expected_action_space = expected_action_space or current[0]
        expected_skill_vocab = expected_skill_vocab or current[1]
        config_dependencies = load_dependencies()
    normalizer.ensure_job_resources(job_tag)
    cache_dir = Path(cache_dir).resolve()
    shard_cache = CompiledShardCache(max_shards)
    inventory = ConversionCacheInventory(
        job_tag=job_tag, cache_dir=cache_dir, normalizer=normalizer,
        expected_action_space=expected_action_space, expected_skill_vocab=expected_skill_vocab,
        int_dtype=int_dtype, float_dtype=float_dtype, shard_size=shard_size,
        shard_cache=shard_cache, expected_config=config_dependencies,
    )
    valid: set[Path] = set()
    pending = []
    for group in groups:
        cached = group.select(inventory.is_current)
        valid.update(cached)
        if len(cached) < group.target_count:
            pending.append((group, (path for path in group.candidates if path not in valid)))
    inventory.save()
    logger.info(
        "转换预检完成: 已有有效=%d 待补=%d",
        len(valid), sum(group.target_count for group in groups) - len(valid),
    )
    if not pending:
        return valid

    # 已有模型兼容缓存不依赖当前 YAML，只有补编译前才核对转换器契约。
    conversion_action_space, conversion_vocab = current or ActionSpace.from_job_tag_with_vocab(job_tag)
    if conversion_action_space != expected_action_space:
        raise ValueError(
            "cache compilation action space mismatch: current YAML differs from the expected "
            "model action contract; restore the matching configuration before recompiling"
        )
    expected_skill_vocab.assert_matches(tuple(conversion_vocab), context="cache compilation")
    if config_dependencies is None:
        config_dependencies = load_dependencies()

    compile_source = partial(
        _compile_raw_source_worker,
        job_tag=job_tag, source=source, encounter=encounter,
        downtime_gap_seconds=downtime_gap_seconds, cache_dir=cache_dir,
        int_dtype=int_dtype, float_dtype=float_dtype, shard_size=shard_size,
        normalizer_contract=normalizer.normalization_contract,
        skill_vocab=expected_skill_vocab, config_dependencies=config_dependencies,
    )
    while True:
        round_paths = []
        for group, candidates in pending:
            needed = group.target_count - sum(path in valid for path in group.candidates)
            round_paths.extend(islice(candidates, needed))
        if not round_paths:
            return valid
        valid.update(_compile_missing_sources(
            round_paths, compile_source=compile_source, inventory=inventory,
            max_workers=max_workers, engine=engine,
        ))


def _compile_missing_sources(
    missing: list[Path],
    *,
    compile_source,
    inventory: ConversionCacheInventory,
    max_workers: int,
    engine: InProcessEngine | None,
) -> list[Path]:
    job_tag = inventory.job_tag
    worker_count = min(max_workers, len(missing))
    if engine is not None:
        worker_count = min(worker_count, engine.capacity)
    valid_paths: list[Path] = []
    failed_count = 0

    def collect(path, get_result):
        nonlocal failed_count
        try:
            samples, shards = get_result()
            if samples <= 0:
                logger.info("raw JSON 无可识别动作，跳过 %s", path.name)
                return
            if not inventory.is_current(path):
                raise ValueError("编译后的缓存未通过复核")
        except Exception as exc:  # noqa: BLE001 -- 单份日志失败时保留其余任务的结果
            failed_count += 1
            _log_compile_failure(path, exc)
            return
        valid_paths.append(path)
        logger.info("训练缓存已编译: source=%s samples=%d shards=%d", path.name, samples, shards)

    owner = InProcessEngine(job_tag, capacity=worker_count) if engine is None else nullcontext(engine)
    with owner as shared_engine:
        if worker_count == 1:
            logger.info("raw JSON 缓存编译: %d 个源文件，串行处理", len(missing))
            for path in missing:
                collect(path, partial(compile_source, path, engine=shared_engine))
        else:
            # 进程数受可用 CPU 限制，在途任务数由用户配置和共享引擎容量决定。
            process_count = min(worker_count, max(1, len(os.sched_getaffinity(0))))
            logger.info(
                "raw JSON 缓存编译: %d 个源文件，%d 个进程共享状态机引擎，在途上限=%d",
                len(missing), process_count, worker_count,
            )
            sources = iter(missing)
            with ProcessCompilePool(engine=shared_engine, job_tag=job_tag, max_processes=process_count) as pool:
                pending = {pool.submit(compile_source, path): path for path in islice(sources, worker_count)}
                while pending:
                    completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in completed:
                        collect(pending.pop(future), future.result)
                        path = next(sources, None)
                        if path is not None:
                            pending[pool.submit(compile_source, path)] = path

    if failed_count:
        logger.error(
            "本轮 raw JSON 缓存编译跳过 %d 个失败文件，继续处理其余文件",
            failed_count,
        )

    inventory.save()
    return valid_paths


def _compile_raw_source_worker(
    source_path: Path,
    *,
    engine: InProcessEngine,
    job_tag: str,
    source: int | None,
    encounter: str | None,
    downtime_gap_seconds: float,
    cache_dir: Path,
    int_dtype,
    float_dtype,
    normalizer_contract: dict[str, object],
    shard_size: int,
    skill_vocab: SkillVocab,
    config_dependencies: dict[str, object],
) -> tuple[int, int]:
    worker_normalizer = Normalizer.from_contract(normalizer_contract)
    worker_normalizer.ensure_job_resources(job_tag)
    source_stamp = FileInventory.snapshot([source_path])
    signature = build_cache_signature(
        source_path,
        int_dtype=int_dtype,
        float_dtype=float_dtype,
        normalizer=worker_normalizer,
        shard_size=shard_size,
    )
    training_payload, _ignored_skill_counts = convert_raw_file(
        source_path,
        job_tag=job_tag,
        source=source,
        encounter=encounter,
        downtime_gap=downtime_gap_seconds,
        engine=engine,
    )
    if training_payload is None:
        return 0, 0

    reader = TrainingSourceReader(training_payload)
    ranking = source_ranking(source_path, reader.ranking)
    worker_normalizer.register_schema(reader.schema)
    history_bank = build_history_bank(
        reader,
        normalizer=worker_normalizer,
        skill_vocab=skill_vocab,
        int_dtype=int_dtype,
    )
    sample_builder = TrainingSampleBuilder(
        int_dtype=int_dtype,
        history_bank=history_bank,
        ranking=ranking,
    )

    def sample_batches():
        for start in range(0, reader.num_samples, shard_size):
            yield sample_builder.build_batch(reader, start, min(start + shard_size, reader.num_samples))

    write_compiled_cache_stream(
        cache_path_for_source(cache_dir, source_path),
        source_path,
        source_stamp=source_stamp,
        signature=signature,
        config_dependencies=config_dependencies,
        reader=reader,
        sample_batches=sample_batches(),
        num_samples=reader.num_samples,
        vocab_signature=tuple(skill_vocab),
        shard_size=shard_size,
        history_bank=history_bank,
    )
    shard_count = (reader.num_samples + shard_size - 1) // shard_size
    return reader.num_samples, shard_count


def _log_compile_failure(source_path: Path, exc: Exception) -> None:
    logger.error(
        "raw JSON 缓存编译失败，跳过并继续: source=%s error=%s",
        source_path,
        exc,
    )
    logger.debug(
        "raw JSON 缓存编译异常详情: source=%s",
        source_path,
        exc_info=(type(exc), exc, exc.__traceback__),
    )
