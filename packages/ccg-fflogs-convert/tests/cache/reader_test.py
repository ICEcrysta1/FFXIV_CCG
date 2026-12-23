"""缓存配置比对及清单复用。"""

from types import SimpleNamespace

import pytest
import torch
from ccg_config.precision import load_precision_config
from ccg_runtime.data.json_io import atomic_write_json
from ccg_runtime.pytorch.serialization import safe_torch_load

from common.policy.data import Normalizer, SkillVocab
from common.policy.data.cache.compiled_cache import (
    cache_path_for_source,
)
from common.policy.data.contracts.action_space import ActionSpace
from common.policy.data.schema import (
    StateFeatureGroup,
    TrainingSchema,
)
from tests import _scene_cache_fixtures as fixtures

scene_cache = fixtures.scene_cache


@pytest.mark.parametrize("saved", [None, {"movement": {"speed": 0.5}}])
def test_compiled_cache_compares_caller_config_map_without_reading_yaml(scene_cache, saved):
    from common.policy.data.cache.compiled_cache import (
        CompiledShardCache,
        load_compiled_cache,
    )

    _, cache_dir, create = scene_cache
    source = create("FRU/90-100/config.json.br")
    artifact = cache_path_for_source(cache_dir, source)
    payload = safe_torch_load(artifact, safe_globals=(TrainingSchema, StateFeatureGroup))
    if saved is not None:
        payload["config_dependencies"] = saved
    else:
        payload.pop("config_dependencies", None)
    torch.save(payload, artifact)
    args = {"signature": payload["cache_signature"], "expected_action_space": ActionSpace.from_job_tag("black_mage"),
                "shard_cache": CompiledShardCache(1)}
    assert load_compiled_cache(artifact, source, **args) is not None
    current = {"movement": {"speed": 0.5}}
    matched = load_compiled_cache(artifact, source, expected_config=current, **args)
    assert (matched is not None) == (saved is not None)
    assert load_compiled_cache(artifact, source, expected_config={"movement": {"speed": 0.6}}, **args) is None


def test_conversion_inventory_only_reloads_changed_and_new_caches(scene_cache, monkeypatch):
    """预检复用真实 PT 的校验结果，变更 raw/manifest/分片后恢复正式校验。"""
    from ccg_fflogs_convert.cache import compiler, reader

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
    original_load = reader.load_raw_compiled_cache
    reads, compiled = [], []

    def load(source, **kwargs):
        reads.append(source)
        return original_load(source, **kwargs)

    monkeypatch.setattr(reader, "load_raw_compiled_cache", load)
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
