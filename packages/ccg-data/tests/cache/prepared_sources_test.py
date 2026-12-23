"""训练与验证文件的只读筛选和缓存校验。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from ccg_config.precision import load_precision_config
from ccg_data.cache import prepared_sources
from ccg_data.cache.compiled_cache import CACHE_FORMAT, cache_path_for_source
from ccg_data.cache.prepared_sources import (
    select_prepared_training_sources,
    select_prepared_validation_sources,
)
from ccg_data.encoding.normalizer import Normalizer

from tests.training._common_fixtures import make_demo_pt, write_test_compiled_cache


def test_validation_selector_reads_real_compiled_pt_from_val_layout(tmp_path):
    """真实 manifest、签名和分片只会从指定阶段的 VAL 副本被选中。"""
    source = make_demo_pt(tmp_path, ["fire_iii", "fire_iv"], fight_id="val_fru")
    from tests.training._common_fixtures import _TEST_TRAINING_PAYLOADS

    validation = tmp_path / "annotated" / "VAL" / "FRU" / "val_fru.json.br"
    validation.parent.mkdir(parents=True)
    validation.write_text("{}", encoding="utf-8", newline="\n")
    cache_dir = tmp_path / ".cache"
    precision = load_precision_config()
    write_test_compiled_cache(
        validation, _TEST_TRAINING_PAYLOADS[source.resolve()], cache_dir,
        {"normalizer": Normalizer(),
         "int_dtype": precision.resolve_int_dtype(),
         "float_dtype": precision.resolve_float_dtype()},
    )
    assert select_prepared_validation_sources(
        cache_dir, data_dir=tmp_path / "annotated", max_files=1,
        job_tag="black_mage", int_dtype=precision.resolve_int_dtype(),
        float_dtype=precision.resolve_float_dtype(),
    ) == [validation]


def test_training_source_selection_requires_precompiled_cache(tmp_path, monkeypatch):
    """训练侧只读取有效缓存，并按转换侧相同顺序从后备文件补位。"""
    source_root = tmp_path / "annotated" / "FRU" / "00-10"
    source_root.mkdir(parents=True)
    sources = [source_root / f"{index}.json.br" for index in range(3)]
    for source in sources:
        source.write_text("{}", encoding="utf-8", newline="\n")

    valid = {sources[1], sources[2]}
    checked: list[Path] = []

    def read_cache(source, **_kwargs):
        checked.append(source)
        return SimpleNamespace(num_samples=3, job_tag="black_mage") if source in valid else None

    monkeypatch.setattr(prepared_sources, "load_compiled_cache_for_source", read_cache)
    selected = prepared_sources.select_prepared_training_sources(
        tmp_path / "annotated", max_files=2, job_tag="black_mage",
        int_dtype="int32", float_dtype="float32", cache_dir=tmp_path / ".cache",
    )
    assert selected == [sources[2], sources[1]]
    assert checked == [sources[0], sources[2], sources[1]]

    valid.clear()
    with pytest.raises(FileNotFoundError, match="先运行训练文件转换"):
        prepared_sources.select_prepared_training_sources(
            tmp_path / "annotated", max_files=2, job_tag="black_mage",
            int_dtype="int32", float_dtype="float32", cache_dir=tmp_path / ".cache",
        )


def test_validation_source_selection_requires_each_encounter_quota(tmp_path, monkeypatch):
    """验证只读 VAL 的 PT；一个副本缺额时，即使另一副本富余也拒绝。"""
    cache_dir = tmp_path / ".cache"
    source_root = tmp_path / "annotated"
    manifests = {}
    for encounter, count in (("FRU", 3), ("M5S", 3)):
        for index in range(count):
            source = source_root / "VAL" / encounter / f"{index}.json.br"
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_text("{}", encoding="utf-8", newline="\n")
            manifest = cache_path_for_source(cache_dir, source)
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.touch()
            manifests[manifest] = source
    raw_source = tmp_path / "raw" / "VAL" / "FRU" / "raw_only.json.br"
    raw_source.parent.mkdir(parents=True)
    raw_source.write_text("{}", encoding="utf-8", newline="\n")
    raw_manifest = cache_path_for_source(cache_dir, raw_source)
    raw_manifest.touch()
    manifests[raw_manifest] = raw_source
    monkeypatch.setattr(
        prepared_sources, "safe_torch_load",
        lambda path, **_kwargs: {"cache_format": CACHE_FORMAT, "source_path": str(manifests[path])},
    )
    valid = set(manifests.values())
    monkeypatch.setattr(
        prepared_sources, "load_compiled_cache_for_source",
        lambda source, **_kwargs: (
            SimpleNamespace(num_samples=3, job_tag="black_mage") if source in valid else None
        ),
    )
    selected = prepared_sources.select_prepared_validation_sources(
        cache_dir, data_dir=source_root, max_files=4, job_tag="black_mage",
        int_dtype="int32", float_dtype="float32",
    )
    assert len(selected) == 4
    assert [sum(path.parent.name == name for path in selected) for name in ("FRU", "M5S")] == [2, 2]
    assert all(path.parent.parent.parent == source_root for path in selected)

    valid.remove(source_root / "VAL" / "FRU" / "0.json.br")
    valid.remove(source_root / "VAL" / "FRU" / "1.json.br")
    with pytest.raises(FileNotFoundError, match="FRU: 1/2"):
        prepared_sources.select_prepared_validation_sources(
            cache_dir, data_dir=source_root, max_files=4, job_tag="black_mage",
            int_dtype="int32", float_dtype="float32",
        )


def test_training_selector_rejects_explicit_val_root(tmp_path):
    with pytest.raises(ValueError, match="训练输入不能指向验证目录"):
        select_prepared_training_sources(
            tmp_path / "annotated" / "VAL", max_files=1, job_tag="black_mage",
            int_dtype="int32", float_dtype="float32", cache_dir=tmp_path / ".cache",
        )
