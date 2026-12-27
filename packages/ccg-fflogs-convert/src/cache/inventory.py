"""转换预检索引与缓存有效性记录。"""

from __future__ import annotations

from pathlib import Path

from ccg_config.versions import (
    CACHE_FORMAT,
    CACHE_VALIDATOR_VERSION,
    TRAINING_SAMPLE_SCHEMA_VERSION,
)
from ccg_data.cache.compiled_cache import (
    build_cache_signature,
    cache_path_for_source,
    load_compiled_cache_for_source,
)
from ccg_runtime.data.file_inventory import FileInventory


class ConversionCacheInventory:
    """转换预检只缓存兼容性结论；正式读取仍走完整 CacheReader 校验。"""

    def __init__(self, *, job_tag: str, cache_dir: Path, **load_options):
        self.job_tag = job_tag
        self.cache_dir = Path(cache_dir)
        self.load_options = load_options
        # 回放只按模型契约读取，不能用它的结果覆盖转换配置的预检记录。
        if load_options.get("expected_config") is None:
            self.inventory = None
            return
        actions = load_options["expected_action_space"]
        context = {
            **build_cache_signature(
                int_dtype=load_options["int_dtype"], float_dtype=load_options["float_dtype"],
                normalizer=load_options["normalizer"], shard_size=load_options["shard_size"],
            ),
            "validator": CACHE_VALIDATOR_VERSION, "format": CACHE_FORMAT,
            "sample_schema_version": TRAINING_SAMPLE_SCHEMA_VERSION,
            "job": job_tag, "config": load_options["expected_config"],
            "actions": [actions.action_keys, actions.action_to_vocab_id, actions.action_is_gcd],
            "vocab": tuple(load_options["expected_skill_vocab"]),
        }
        self.inventory = FileInventory(self.cache_dir / ".conversion-inventory.json", context=context)

    def is_current(self, source: Path) -> bool:
        def validate():
            cached = load_compiled_cache_for_source(source, cache_dir=self.cache_dir, **self.load_options)
            valid = cached is not None and cached.num_samples > 0 and cached.job_tag == self.job_tag
            return valid, cached.shard_paths if valid else ()

        if self.inventory is None:
            return validate()[0]
        manifest = cache_path_for_source(self.cache_dir, source)
        return self.inventory.check(
            manifest, paths=[source, manifest], validate=validate,
        ) is True

    def save(self) -> None:
        if self.inventory is not None:
            self.inventory.save()
