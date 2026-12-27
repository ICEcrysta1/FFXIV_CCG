"""数据阶段目录映射与下载、转换共用布局的回归测试。"""

import pytest
from ccg_config.json import write_json
from ccg_runtime.data.layout import (
    PERCENTILE_BUCKETS,
    find_dataset_json_files,
    map_dataset_output_path,
    percentile_bucket,
    percentile_directory,
)


def test_conversion_layout_preserves_every_bucket(tmp_path):
    raw_root = tmp_path / "raw"
    cache_root = tmp_path / ".cache"
    for percentile in range(0, 101, 10):
        bucket = percentile_bucket(percentile)
        source = percentile_directory(raw_root / "FRU", bucket) / f"fight_{percentile}.json.br"
        output = map_dataset_output_path(source, source_root=raw_root, output_root=cache_root)
        assert output == cache_root / "FRU" / bucket / source.name
        assert output.with_suffix(".pt").parent == output.parent
    assert PERCENTILE_BUCKETS[0] == "90-100"
    assert PERCENTILE_BUCKETS[-1] == "00-10"
    assert len(PERCENTILE_BUCKETS) == 10
    assert not cache_root.exists()


@pytest.mark.parametrize("bucket", ["0-10", "40-60", "../FRU", "/90-100", ""])
def test_invalid_bucket_cannot_change_output_directory(tmp_path, bucket):
    with pytest.raises(ValueError, match="invalid percentile bucket"):
        percentile_directory(tmp_path / "FRU", bucket)


@pytest.mark.parametrize("source", ["../outside.json.br", "."])
def test_mapping_requires_source_inside_input_root(tmp_path, source):
    with pytest.raises(ValueError):
        map_dataset_output_path(
            tmp_path / "raw" / source,
            source_root=tmp_path / "raw",
            output_root=tmp_path / ".cache",
        )


@pytest.mark.parametrize("relative", ["old.json.br", "FRU/old.json.br", "FRU/00-10/fight.json.br"])
def test_mapping_preserves_existing_layout_and_filename(tmp_path, relative):
    output = map_dataset_output_path(
        tmp_path / "raw" / relative,
        source_root=tmp_path / "raw",
        output_root=tmp_path / ".cache",
    )
    assert output == tmp_path / ".cache" / relative


def test_dataset_discovery_ignores_plain_json_and_directories(tmp_path):
    write_json(tmp_path / "old.json", {})
    compressed_name = tmp_path / "directory.json.br"
    compressed_name.mkdir()
    source = compressed_name / "fight.json.br"
    source.touch()
    assert find_dataset_json_files(tmp_path) == [source]


@pytest.mark.parametrize("stage", ["raw", ".cache"])
def test_stage_root_is_inferred_without_each_script_deciding_layout(tmp_path, stage):
    source = tmp_path / stage / "FRU/00-10/fight.json.br"
    output = map_dataset_output_path(source, output_root=tmp_path / ".cache")
    assert output == tmp_path / ".cache/FRU/00-10/fight.json.br"


def test_standalone_input_remains_flat_and_custom_source_root_is_supported(tmp_path):
    source = tmp_path / "custom/FRU/00-10/fight.json.br"
    assert map_dataset_output_path(source, output_root=tmp_path / ".cache") == tmp_path / ".cache/fight.json.br"
    assert map_dataset_output_path(
        source, source_root=tmp_path / "custom", output_root=tmp_path / ".cache",
    ) == tmp_path / ".cache/FRU/00-10/fight.json.br"
