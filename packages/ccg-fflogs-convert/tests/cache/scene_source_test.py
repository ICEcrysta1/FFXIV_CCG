"""参考场景只读选择与缓存有效性回归测试。"""

import io
from pathlib import Path

import pytest
import torch
from ccg_config.precision import load_precision_config
from ccg_fflogs_convert.cache.scene_source import find_prepared_scene_source
from ccg_runtime.pytorch.serialization import safe_torch_load

from common.policy.data import Normalizer
from common.policy.data.cache.compiled_cache import (
    CACHE_FORMAT,
    cache_path_for_source,
)
from common.policy.data.contracts.action_space import ActionSpace
from common.policy.data.schema import (
    StateFeatureGroup,
    TrainingSchema,
)
from tests import _scene_cache_fixtures as fixtures
from tests._scene_cache_fixtures import _scene_sample

scene_cache = fixtures.scene_cache


def _select(root: Path, cache_dir: Path) -> Path:
    return find_prepared_scene_source(
        root, cache_dir=cache_dir, job_tag="black_mage", cache_shard_size=768,
        expected_action_space=ActionSpace.from_job_tag("black_mage"),
    )


def test_scene_source_prefers_high_bucket_across_encounters(scene_cache):
    root, cache_dir, create = scene_cache
    create("AAA/00-10/a.json.br")
    create("AAA/80-90/a.json.br")
    create("VAL/AAA/a.json.br")
    create("ZZZ/90-100/b.json.br")
    expected = create("ZZZ/90-100/a.json.br")
    assert _select(root, cache_dir) == expected
    assert _select(root, cache_dir) == expected


@pytest.mark.parametrize("config_problem", ["missing", "missing_movement", "invalid_yaml"])
def test_readonly_cache_consumers_do_not_load_conversion_yaml(scene_cache, monkeypatch, config_problem):
    """转换 YAML 缺失或损坏时，已有缓存仍可供训练、VAL 和回放读取。"""
    import builtins

    from ccg_config.fflogs_convert import CONVERT_DEFAULT_CONFIG_PATH
    from ccg_fflogs_convert.cache.reader import load_raw_compiled_cache

    from common.policy.data.cache.prepared_sources import (
        select_prepared_training_sources,
        select_prepared_validation_sources,
    )
    from training import TrainingDataset

    root, cache_dir, create = scene_cache
    source = create("FRU/90-100/a.json.br")
    validation_source = create("VAL/FRU/a.json.br")
    before = {path: path.read_bytes() for path in cache_dir.rglob("*.pt")}
    original_open = builtins.open

    def open_with_broken_conversion_config(file, *args, **kwargs):
        if isinstance(file, (str, Path)) and Path(file).resolve() == CONVERT_DEFAULT_CONFIG_PATH:
            if config_problem == "missing":
                raise FileNotFoundError(file)
            return io.StringIO("convert_fflogs: {}" if config_problem == "missing_movement" else "[")
        return original_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", open_with_broken_conversion_config)
    precision = load_precision_config()
    normalizer = Normalizer()
    normalizer.ensure_job_resources("black_mage")
    actions = ActionSpace.from_job_tag("black_mage")
    args = {"int_dtype": precision.resolve_int_dtype(), "float_dtype": precision.resolve_float_dtype(),
                "cache_dir": cache_dir}
    assert _select(root, cache_dir) == source
    assert select_prepared_training_sources(root, max_files=1, job_tag="black_mage", shard_size=768, **args) == [source]
    assert select_prepared_validation_sources(max_files=1, data_dir=root, job_tag="black_mage",
                                             shard_size=768, **args) == [validation_source]
    dataset = TrainingDataset([source], expected_action_space=actions, normalizer=normalizer,
                              context_capacity=1024,
                              job_tag="black_mage", compiled_cache_shard_size=768, **args)
    restored = object.__new__(TrainingDataset)
    restored.__setstate__(dataset.__getstate__())
    assert len(dataset) == len(restored) == 1
    reader = load_raw_compiled_cache(source, expected_action_space=actions, normalizer=normalizer,
                                    shard_size=768, **args)
    assert reader is not None and reader.num_samples == 1
    assert before == {path: path.read_bytes() for path in cache_dir.rglob("*.pt")}


@pytest.mark.parametrize("invalid", ["missing", "stale", "format", "job", "empty", "shard", "corrupt"])
def test_scene_source_skips_invalid_cache_without_writing(scene_cache, invalid):
    root, cache_dir, create = scene_cache
    create("AAA/90-100/a.json.br", invalid=invalid)
    expected = create("ZZZ/80-90/a.json.br")
    before = {path: (path.stat().st_mtime_ns, path.read_bytes()) for path in cache_dir.rglob("*.pt")}
    assert _select(root, cache_dir) == expected
    after = {path: (path.stat().st_mtime_ns, path.read_bytes()) for path in cache_dir.rglob("*.pt")}
    assert before == after


def test_scene_source_rejects_legacy_flat_cache(scene_cache):
    root, cache_dir, create = scene_cache
    create("FRU/90-100/a.json.br", legacy=True)
    with pytest.raises(FileNotFoundError, match="先运行训练文件转换"):
        _select(root, cache_dir)


def test_scene_source_requires_existing_valid_cache(scene_cache):
    root, cache_dir, create = scene_cache
    create("FRU/90-100/a.json.br", invalid="missing")
    with pytest.raises(FileNotFoundError, match="先运行训练文件转换"):
        _select(root, cache_dir)
    assert not cache_dir.exists()


@pytest.mark.parametrize("later_shard", [False, True])
@pytest.mark.parametrize("damage", [
    "truncated", "missing_format", "missing_samples", "invalid_samples",
    "short_samples", "invalid_sample",
])
def test_scene_source_skips_damaged_shard(scene_cache, later_shard, damage, caplog):
    root, cache_dir, create = scene_cache
    broken = create("AAA/90-100/a.json.br")
    expected = create("ZZZ/80-90/a.json.br")
    manifest = cache_path_for_source(cache_dir, broken)
    payload = safe_torch_load(manifest, safe_globals=(TrainingSchema, StateFeatureGroup))
    shard = manifest.parent / payload["shard_files"][0]
    if later_shard:
        # 第一片完整且可读，损坏只发生在后续分片。
        torch.save({"cache_format": CACHE_FORMAT, "samples": [_scene_sample()] * 768}, shard)
        shard = manifest.with_suffix(".second.pt")
        payload["num_samples"] = 769
        payload["shard_files"].append(shard.name)
        torch.save(payload, manifest)

    shard_payload = {"cache_format": CACHE_FORMAT, "samples": [_scene_sample()]}
    if damage == "missing_format":
        del shard_payload["cache_format"]
    elif damage == "missing_samples":
        del shard_payload["samples"]
    elif damage == "invalid_samples":
        shard_payload["samples"] = {}
    elif damage == "short_samples":
        shard_payload["samples"] = []
    elif damage == "invalid_sample":
        shard_payload["samples"] = [None]
    torch.save(shard_payload, shard)
    if damage == "truncated":
        shard.write_bytes(shard.read_bytes()[:64])

    before = {path: path.read_bytes() for path in cache_dir.rglob("*.pt")}
    assert _select(root, cache_dir) == expected
    assert "跳过分片不可读取的参考场景" in caplog.text
    assert before == {path: path.read_bytes() for path in cache_dir.rglob("*.pt")}


def test_scene_source_reports_no_usable_cache_when_all_shards_are_broken(scene_cache):
    root, cache_dir, create = scene_cache
    source = create("FRU/90-100/a.json.br")
    manifest = cache_path_for_source(cache_dir, source)
    shard = manifest.with_suffix(".shard.pt")
    shard.write_bytes(b"broken")
    with pytest.raises(FileNotFoundError, match="先运行训练文件转换"):
        _select(root, cache_dir)


def test_scene_source_does_not_hide_memory_error(scene_cache, monkeypatch):
    from common.policy.data.cache.compiled_cache import CompiledCacheReader

    root, cache_dir, create = scene_cache
    create("FRU/90-100/a.json.br")

    def fail(*_args):
        raise MemoryError("test allocation failure")

    monkeypatch.setattr(CompiledCacheReader, "samples", fail)
    with pytest.raises(MemoryError, match="test allocation failure"):
        _select(root, cache_dir)
