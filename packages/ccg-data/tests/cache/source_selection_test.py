"""训练来源的副本配额与目录分组。"""

from __future__ import annotations

from collections import Counter

import pytest
from ccg_cli.convert import _resolve_input_files
from ccg_config.json_br import write_json_br
from ccg_data.cache import source_selection as cache_paths_module
from ccg_data.cache.source_selection import (
    select_training_raw_path_groups,
    select_training_raw_paths,
    select_validation_raw_path_groups,
)
from ccg_runtime.data.layout import PERCENTILE_BUCKETS, find_dataset_json_files


def test_select_training_raw_paths_covers_grouped_selection_branches(tmp_path):
    first = tmp_path / "FRU"
    second = tmp_path / "M12s"
    first.mkdir()
    second.mkdir()
    for index in range(3):
        (first / f"fight-{index}.json.br").touch()
    (second / "fight-0.json.br").touch()

    assert len(select_training_raw_paths(tmp_path, max_files=None)) == 4
    selected = select_training_raw_paths(tmp_path, max_files=3)
    assert len(selected) == 3
    assert sum(path.parent.name == "FRU" for path in selected) == 2
    assert sum(path.parent.name == "M12s" for path in selected) == 1


def test_training_quotas_ignore_directory_sizes_and_reject_cross_fill(tmp_path):
    directory_counts = {"FRU": 4, "M5s": 6, "M11s": 10, "M12s": 8}
    for directory_name, count in directory_counts.items():
        directory = tmp_path / directory_name
        directory.mkdir()
        for index in range(count):
            (directory / f"sample_{index:03d}.json.br").touch()

    selected = select_training_raw_paths(tmp_path, max_files=14)

    assert len(set(selected)) == len(selected) == 14
    assert Counter(path.parent.name for path in selected) == {
        "FRU": 4,
        "M5s": 3,
        "M11s": 4,
        "M12s": 3,
    }
    with pytest.raises(FileNotFoundError, match="FRU: 4/5"):
        select_training_raw_paths(tmp_path, max_files=17)


def test_validation_groups_are_fixed_per_encounter_without_cross_fill(tmp_path):
    for encounter, count in (("FRU", 3), ("M5S", 8)):
        for index in range(count):
            source = tmp_path / "raw" / "VAL" / encounter / f"{index}.json.br"
            source.parent.mkdir(parents=True, exist_ok=True)
            write_json_br(source, {})
    groups = select_validation_raw_path_groups(tmp_path / "raw", 10)
    assert [(group.directory_name, group.target_count) for group in groups] == [
        ("VAL/FRU", 5), ("VAL/M5S", 5),
    ]
    assert [len(group.candidates) for group in groups] == [3, 8]
    assert select_validation_raw_path_groups(tmp_path / "raw" / "FRU", 10) == groups


def test_validation_hundred_files_uses_fixed_remainder_order(tmp_path):
    root = tmp_path / "raw"
    validation = root / "VAL"
    for encounter in ("FRU", "M5S", "P12S"):
        directory = validation / encounter
        directory.mkdir(parents=True)
        (directory / "fight.json.br").touch()
    (validation / "AAA-empty").mkdir()
    (validation / "AAA-link").symlink_to(validation / "FRU", target_is_directory=True)
    groups = select_validation_raw_path_groups(root, 100)
    assert [(group.directory_name, group.target_count) for group in groups] == [
        ("VAL/FRU", 34), ("VAL/M5S", 33), ("VAL/P12S", 33),
    ]
    with pytest.raises(ValueError, match="validation_files=2 小于验证副本数 3"):
        select_validation_raw_path_groups(root, 2)


def test_conversion_groups_by_encounter_and_bucket(tmp_path):
    for relative in ["FRU/00-10/low.json.br", "FRU/90-100/high.json.br", "M5s/old.json.br"]:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json_br(path, {})
    (tmp_path / "FRU/readme.txt").write_text("", encoding="utf-8")
    discovered = find_dataset_json_files(tmp_path)
    assert len(discovered) == 3
    assert _resolve_input_files([str(tmp_path)]) == sorted(discovered, key=lambda path: str(path).casefold())
    groups = select_training_raw_path_groups(tmp_path)
    assert [(group.directory_name, group.target_count) for group in groups] == [
        ("FRU/90-100", 1), ("FRU/00-10", 1), ("M5s", 1),
    ]
    assert {path for group in groups for path in group.candidates} == set(discovered)


def test_training_selection_excludes_val_and_rejects_explicit_validation_paths(tmp_path):
    training = tmp_path / "raw" / "FRU/90-100/train.json.br"
    validation = tmp_path / "raw" / "VAL/FRU/val.json.br"
    for path in (training, validation):
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json_br(path, {})

    stage_groups = select_training_raw_path_groups(tmp_path / "raw")
    assert [path for group in stage_groups for path in group.primary_paths] == [training]
    for directory in (validation.parent, validation.parent.parent):
        with pytest.raises(ValueError, match="训练输入不能指向验证目录"):
            select_training_raw_path_groups(directory)


def test_quota_excludes_links_between_training_and_validation(tmp_path):
    root = tmp_path / "raw"
    train = root / "FRU" / "90-100" / "train.json.br"
    val = root / "VAL" / "FRU" / "val.json.br"
    for source in (train, val):
        source.parent.mkdir(parents=True)
        source.touch()
    (train.parent / val.name).symlink_to(val)
    (root / "links").mkdir()
    (root / "links" / val.name).symlink_to(val)
    (val.parent / train.name).symlink_to(train)
    (root / "VAL" / "M5S").symlink_to(train.parent, target_is_directory=True)

    assert select_training_raw_paths(root, max_files=1) == [train]
    assert [group.directory_name for group in select_training_raw_path_groups(root)] == ["FRU/90-100"]
    groups = select_validation_raw_path_groups(root, 2)
    assert [(group.directory_name, group.target_count, group.candidates) for group in groups] == [
        ("VAL/FRU", 2, (val,)),
    ]


def test_max_files_balances_buckets_and_keeps_fallback_within_bucket(tmp_path):
    for bucket, count in (("90-100", 4), ("00-10", 4), ("40-50", 1)):
        directory = tmp_path / "FRU" / bucket
        directory.mkdir(parents=True)
        for index in range(count):
            write_json_br(directory / f"fight-{index}.json.br", {})

    groups = select_training_raw_path_groups(tmp_path, max_files=5)
    assert [(group.directory_name, group.target_count) for group in groups] == [
        ("FRU/90-100", 2), ("FRU/40-50", 1), ("FRU/00-10", 2),
    ]
    assert all({path.parent.name for path in group.candidates} == {group.directory_name.split("/")[-1]} for group in groups)


@pytest.mark.parametrize("input_root", ["raw", "raw/FRU"])
def test_encounter_root_and_stage_root_balance_the_same_buckets(tmp_path, input_root):
    stage_root = tmp_path / "raw"
    for bucket, count in (("90-100", 100), ("00-10", 10)):
        directory = stage_root / "FRU" / bucket
        directory.mkdir(parents=True)
        for index in range(count):
            write_json_br(directory / f"fight-{index:03d}.json.br", {})

    groups = select_training_raw_path_groups(tmp_path / input_root, max_files=10)
    assert [(group.directory_name, group.target_count) for group in groups] == [
        ("FRU/90-100", 5), ("FRU/00-10", 5),
    ]
    assert all(
        {path.parent.name for path in group.candidates} == {group.directory_name.split("/")[-1]}
        for group in groups
    )


def test_bucket_root_preserves_encounter_and_bucket(tmp_path):
    bucket_root = tmp_path / "raw" / "FRU" / "90-100"
    bucket_root.mkdir(parents=True)
    for index in range(4):
        write_json_br(bucket_root / f"fight-{index}.json.br", {})

    groups = select_training_raw_path_groups(bucket_root, max_files=2)
    assert [(group.directory_name, group.target_count) for group in groups] == [
        ("FRU/90-100", 2),
    ]


def test_fru_small_quotas_span_buckets_and_larger_quotas_stay_balanced(tmp_path):
    for bucket in PERCENTILE_BUCKETS:
        directory = tmp_path / "FRU" / bucket
        directory.mkdir(parents=True)
        for index in range(20):
            write_json_br(directory / f"fight-{index:02d}.json.br", {})

    groups = select_training_raw_path_groups(tmp_path, max_files=100)
    assert len(groups) == 10
    assert [group.directory_name for group in groups] == [f"FRU/{bucket}" for bucket in PERCENTILE_BUCKETS]
    assert [group.target_count for group in groups] == [10] * 10
    assert all(len(group.candidates) == 20 for group in groups)

    assert [group.target_count for group in select_training_raw_path_groups(tmp_path, max_files=1)] == [
        0, 0, 0, 0, 1, 0, 0, 0, 0, 0,
    ]
    assert [group.target_count for group in select_training_raw_path_groups(tmp_path, max_files=2)] == [
        1, 0, 0, 0, 0, 0, 0, 0, 0, 1,
    ]
    assert [group.target_count for group in select_training_raw_path_groups(tmp_path, max_files=5)] == [
        1, 0, 1, 0, 1, 0, 0, 1, 0, 1,
    ]
    assert [group.target_count for group in select_training_raw_path_groups(tmp_path, max_files=128)] == [
        13, 13, 13, 13, 13, 13, 13, 13, 12, 12,
    ]


def test_missing_dataset_directory_remains_empty(tmp_path):
    assert find_dataset_json_files(tmp_path / "missing") == []
    assert select_training_raw_path_groups(tmp_path / "missing") == ()


def test_select_training_raw_paths_accepts_direct_file(tmp_path):
    direct_raw = tmp_path / "direct.json.br"
    direct_raw.touch()
    assert cache_paths_module.select_training_raw_paths(tmp_path, max_files=1) == [direct_raw]
    assert cache_paths_module.select_training_raw_paths(tmp_path) == [direct_raw]
    assert cache_paths_module.select_training_raw_paths(tmp_path, max_files=0) == [direct_raw]
