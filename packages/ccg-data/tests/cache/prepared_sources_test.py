"""训练文件的只读筛选和缓存校验。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from ccg_config.json_br import write_json_br
from ccg_data.cache import prepared_sources


def test_training_source_selection_requires_precompiled_cache(tmp_path, monkeypatch):
    """训练侧只读取有效缓存，并按转换侧相同顺序从后备文件补位。"""
    source_root = tmp_path / "raw" / "FRU" / "00-10"
    source_root.mkdir(parents=True)
    sources = [source_root / f"{index}.json.br" for index in range(3)]
    for source in sources:
        write_json_br(source, {})

    valid = {sources[1], sources[2]}
    checked: list[Path] = []

    def read_cache(source, **_kwargs):
        checked.append(source)
        return SimpleNamespace(num_samples=3, job_tag="black_mage") if source in valid else None

    monkeypatch.setattr(prepared_sources, "load_compiled_cache_for_source", read_cache)
    selected = prepared_sources.select_prepared_training_sources(
        tmp_path / "raw", max_files=2, job_tag="black_mage",
        int_dtype="int32", float_dtype="float32", cache_dir=tmp_path / ".cache",
    )
    assert selected == [sources[2], sources[1]]
    assert checked == [sources[0], sources[2], sources[1]]

    valid.clear()
    with pytest.raises(FileNotFoundError, match="先运行训练文件转换"):
        prepared_sources.select_prepared_training_sources(
            tmp_path / "raw", max_files=2, job_tag="black_mage",
            int_dtype="int32", float_dtype="float32", cache_dir=tmp_path / ".cache",
        )
