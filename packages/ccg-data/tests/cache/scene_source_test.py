"""参考场景只读选择与缓存有效性回归测试。"""

import io
from pathlib import Path

import pytest
from ccg_contracts.action_space import ActionSpace
from ccg_data.cache.compiled_cache import cache_path_for_source, pack_compiled_shard
from ccg_data.cache.scene_source import find_prepared_scene_source
from ccg_data.encoding.normalizer import Normalizer
from ccg_fixtures import scene_cache as fixtures
from ccg_fixtures.scene_cache import _scene_sample
from ccg_kernels.pytorch.precision import load_tensor_dtypes
from ccg_kernels.pytorch.serialization import safe_torch_load, write_pt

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

    from ccg_data.cache.compiled_cache import load_compiled_cache_for_source
    from ccg_data.cache.prepared_sources import (
        select_prepared_training_sources,
        select_prepared_validation_sources,
    )
    from ccg_data.dataset import TrainingDataset
    from ccg_fflogs_convert.config import CONVERT_DEFAULT_CONFIG_PATH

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
    precision = load_tensor_dtypes()
    normalizer = Normalizer()
    normalizer.ensure_job_resources("black_mage")
    actions = ActionSpace.from_job_tag("black_mage")
    args = {"int_dtype": precision.int_dtype, "float_dtype": precision.float_dtype,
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
    reader = load_compiled_cache_for_source(source, expected_action_space=actions, normalizer=normalizer,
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
    "truncated", "missing_format", "missing_columns", "invalid_columns",
    "short_column", "invalid_label",
])
def test_scene_source_skips_damaged_shard(scene_cache, later_shard, damage, caplog):
    root, cache_dir, create = scene_cache
    broken = create("AAA/90-100/a.json.br")
    expected = create("ZZZ/80-90/a.json.br")
    manifest = cache_path_for_source(cache_dir, broken)
    payload = safe_torch_load(manifest)
    shard = manifest.parent / payload["shard_files"][0]
    if later_shard:
        # 第一片完整且可读，损坏只发生在后续分片。
        write_pt(shard, pack_compiled_shard([_scene_sample()] * 768, shard_index=0))
        shard = manifest.with_suffix(".second.pt")
        payload["num_samples"] = 769
        payload["shard_files"].append(shard.name)
        write_pt(manifest, payload)

    shard_payload = pack_compiled_shard([_scene_sample()], shard_index=int(later_shard))
    if damage == "missing_format":
        del shard_payload["cache_format"]
    elif damage == "missing_columns":
        del shard_payload["columns"]
    elif damage == "invalid_columns":
        shard_payload["columns"] = []
    elif damage == "short_column":
        shard_payload["columns"]["action_legal_mask"] = shard_payload["columns"]["action_legal_mask"][:0]
    elif damage == "invalid_label":
        shard_payload["fields"]["label_index"][0] = -1
    write_pt(shard, shard_payload)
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
    from ccg_data.cache.compiled_cache import CompiledCacheReader

    root, cache_dir, create = scene_cache
    create("FRU/90-100/a.json.br")

    def fail(*_args):
        raise MemoryError("test allocation failure")

    monkeypatch.setattr(CompiledCacheReader, "samples", fail)
    with pytest.raises(MemoryError, match="test allocation failure"):
        _select(root, cache_dir)
