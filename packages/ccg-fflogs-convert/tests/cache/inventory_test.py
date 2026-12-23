"""转换预检索引的缓存复用与失效。"""

from types import SimpleNamespace

from ccg_config.precision import load_precision_config
from ccg_contracts.action_space import ActionSpace
from ccg_contracts.skill_vocab import SkillVocab
from ccg_data.cache.compiled_cache import (
    cache_path_for_source,
)
from ccg_data.encoding.normalizer import Normalizer
from ccg_runtime.data.json_io import atomic_write_json

from tests import _scene_cache_fixtures as fixtures

scene_cache = fixtures.scene_cache


def test_conversion_inventory_only_reloads_changed_and_new_caches(scene_cache, monkeypatch):
    """预检复用真实 PT 的校验结果，变更 raw/manifest/分片后恢复正式校验。"""
    from ccg_fflogs_convert.cache import compiler, inventory

    _, cache_dir, create = scene_cache
    sources = [create(f"FRU/90-100/{name}.json.br") for name in ("a", "b", "c", "d")]
    actions = ActionSpace.from_job_tag("black_mage")
    vocab = SkillVocab.build_from_job_tag("black_mage")
    precision = load_precision_config()
    args = {"job_tag": "black_mage", "normalizer": Normalizer(), "cache_dir": cache_dir, "shard_size": 768,
                "int_dtype": precision.resolve_int_dtype(), "float_dtype": precision.resolve_float_dtype(),
                "expected_action_space": actions, "expected_skill_vocab": vocab,
                "engine": SimpleNamespace(job_tag="black_mage", capacity=2)}
    assert compiler.precompile_raw_training_caches(sources, **args) == sources
    original_load = inventory.load_compiled_cache_for_source
    reads, compiled = [], []

    def load(source, **kwargs):
        reads.append(source)
        return original_load(source, **kwargs)

    monkeypatch.setattr(inventory, "load_compiled_cache_for_source", load)
    assert compiler.precompile_raw_training_caches(sources, **args) == sources
    assert reads == []

    atomic_write_json(sources[1], {"changed": True})
    manifest = cache_path_for_source(cache_dir, sources[2])
    manifest.write_bytes(b"broken")
    shard = cache_path_for_source(cache_dir, sources[3]).with_suffix(".shard.pt")
    shard.unlink()
    new = create("FRU/90-100/z-new.json.br", invalid="missing")
    expected = {sources[1], sources[2], sources[3], new}

    def compile_worker(path, **_kwargs):
        compiled.append(path)
        return 1, 1

    monkeypatch.setattr(compiler, "_compile_raw_source_worker", compile_worker)
    # 模拟 worker 只报告成功却未写入有效文件，复核后只能计入未变化的第一份。
    assert compiler.precompile_raw_training_caches([*sources, new], **args) == [sources[0]]
    assert set(compiled) == expected
    assert set(reads) == expected
