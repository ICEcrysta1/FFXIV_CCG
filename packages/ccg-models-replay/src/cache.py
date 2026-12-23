"""跨回放会话复用已编译分片，按模型输入契约加载或补编译场景。"""

from __future__ import annotations

import logging
from collections import OrderedDict
from pathlib import Path
from threading import RLock

from ccg_config.precision import load_precision_config
from ccg_config.replay import AutoregressiveReplayConfig
from ccg_contracts.action_space import ActionSpace
from ccg_contracts.skill_vocab import SkillVocab
from ccg_data.cache.compiled_cache import (
    CompiledCacheReader,
    CompiledShardCache,
    cache_path_for_source,
    load_compiled_cache_for_source,
)
from ccg_data.encoding.normalizer import Normalizer
from ccg_fflogs_convert.cache.compiler import precompile_raw_training_caches
from ccg_runtime.data.file_inventory import FileInventory
from ccg_runtime.engine.backend import InProcessEngine

logger = logging.getLogger(__name__)


class ReplayCacheStore:
    """跨多条 replay 轨迹复用 compiled cache reader 与 shard LRU。"""

    def __init__(self, *, max_shards: int, max_readers: int = 16):
        if max_readers < 1:
            raise ValueError("max_readers must be positive")
        self._lock = RLock()
        self._max_readers = max_readers
        self._shard_cache = CompiledShardCache(max_shards)
        self._readers: OrderedDict[Path, tuple[tuple, dict, CompiledCacheReader]] = OrderedDict()
        precision = load_precision_config()
        self._int_dtype = precision.resolve_int_dtype()
        self._float_dtype = precision.resolve_float_dtype()

    def load(
        self,
        config: AutoregressiveReplayConfig,
        *,
        job_tag: str,
        normalizer: Normalizer,
        expected_action_space: ActionSpace,
        expected_skill_vocab: SkillVocab,
        engine: InProcessEngine,
    ) -> CompiledCacheReader:
        """共享 reader 与 shard；并发首次加载只执行一次，缓存容量有界。"""
        if engine is None:
            raise ValueError("replay cache loading requires a shared engine")
        source = config.scene_json_path.resolve()
        manifest = cache_path_for_source(config.cache_dir, source)
        normalizer.ensure_job_resources(job_tag)
        contract = (
            job_tag, config.cache_shard_size, normalizer.cache_signature,
            expected_action_space, tuple(expected_skill_vocab),
        )
        with self._lock:
            stamp = FileInventory.snapshot((source, manifest))
            cached = self._readers.get(manifest)
            if cached is not None and cached[0] == contract and cached[1] == stamp:
                self._readers.move_to_end(manifest)
                return cached[2]

            options = {
                "cache_dir": config.cache_dir, "shard_size": config.cache_shard_size,
                "normalizer": normalizer, "expected_action_space": expected_action_space,
                "expected_skill_vocab": expected_skill_vocab,
                "int_dtype": self._int_dtype, "float_dtype": self._float_dtype,
            }
            reader = load_compiled_cache_for_source(source, shard_cache=self._shard_cache, **options)
            if reader is None:
                logger.info("回放缓存缺失或过期，补编译 %s", source)
                precompile_raw_training_caches(
                    [source], job_tag=job_tag, engine=engine, max_shards=config.cache_max_shards, **options,
                )
                stamp = FileInventory.snapshot((source, manifest))
                reader = load_compiled_cache_for_source(source, shard_cache=self._shard_cache, **options)
                if reader is None:
                    raise FileNotFoundError(f"compiled cache not found or stale after compilation: {source}")
            self._readers[manifest] = (contract, stamp, reader)
            self._readers.move_to_end(manifest)
            while len(self._readers) > self._max_readers:
                self._readers.popitem(last=False)
            return reader

    def prepare(self, configs, *, job_tag, normalizer, expected_action_space, expected_skill_vocab, engine, workers):
        """按缓存契约集中补编译；使用尚未被回放占用的共享队列容量。"""
        groups = {}
        for config in configs:
            key = (Path(config.cache_dir).resolve(), config.cache_shard_size, config.cache_max_shards)
            groups.setdefault(key, []).append(Path(config.scene_json_path))
        for (cache_dir, shard_size, max_shards), paths in groups.items():
            precompile_raw_training_caches(
                paths, job_tag=job_tag, normalizer=normalizer,
                expected_action_space=expected_action_space,
                expected_skill_vocab=expected_skill_vocab,
                int_dtype=self._int_dtype, float_dtype=self._float_dtype,
                cache_dir=cache_dir, shard_size=shard_size, max_shards=max_shards,
                max_workers=workers, engine=engine,
            )
