"""训练来源的副本配额与目录分组。"""

from __future__ import annotations

from collections import Counter

import pytest
from ccg_cli.convert import _resolve_input_files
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


def test_select_training_raw_paths_reports_internal_allocation_mismatch(tmp_path, monkeypatch):
    group = tmp_path / "FRU"
    other_group = tmp_path / "M12s"
    group.mkdir()
    other_group.mkdir()
    (group / "fight.json.br").touch()
    (other_group / "fight.json.br").touch()
    monkeypatch.setattr(cache_paths_module, "zip", lambda *_args: iter(()), raising=False)

    with pytest.raises(RuntimeError, match="proportional raw selection mismatch"):
        select_training_raw_paths(tmp_path, max_files=1)


def test_select_training_raw_paths_uses_directory_proportions(tmp_path):
    directory_counts = {"FRU": 4, "M5s": 6, "M11s": 10, "M12s": 8}
    for directory_name, count in directory_counts.items():
        directory = tmp_path / directory_name
        directory.mkdir()
        for index in range(count):
            (directory / f"sample_{index:03d}.json.br").touch()

    selected = select_training_raw_paths(tmp_path, max_files=14)

    assert len(selected) == 14
    assert Counter(path.parent.name for path in selected) == {
        "FRU": 2,
        "M5s": 3,
        "M11s": 5,
        "M12s": 4,
    }


def test_validation_groups_are_fixed_per_encounter_without_cross_fill(tmp_path):
    for encounter, count in (("FRU", 3), ("M5S", 8)):
        for index in range(count):
            source = tmp_path / "annotated" / "VAL" / encounter / f"{index}.json.br"
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_text("{}", encoding="utf-8", newline="\n")
    groups = select_validation_raw_path_groups(tmp_path / "annotated", 10)
    assert [(group.directory_name, group.target_count) for group in groups] == [
        ("FRU", 5), ("M5S", 5),
    ]
    assert [len(group.candidates) for group in groups] == [3, 8]
    assert select_validation_raw_path_groups(tmp_path / "annotated" / "FRU", 10) == groups


def test_validation_groups_include_raw_encounter_missing_annotation(tmp_path):
    raw = tmp_path / "raw" / "VAL" / "FRU" / "fight.json.br"
    raw.parent.mkdir(parents=True)
    raw.write_text("{}", encoding="utf-8", newline="\n")
    groups = select_validation_raw_path_groups(tmp_path / "annotated", 4)
    assert [(group.directory_name, group.target_count, group.candidates) for group in groups] == [
        ("FRU", 4, ()),
    ]


def test_validation_hundred_files_uses_fixed_remainder_order(tmp_path):
    for encounter in ("FRU", "M5S", "P12S"):
        (tmp_path / "raw" / "VAL" / encounter).mkdir(parents=True)
    groups = select_validation_raw_path_groups(tmp_path / "annotated", 100)
    assert [(group.directory_name, group.target_count) for group in groups] == [
        ("FRU", 34), ("M5S", 33), ("P12S", 33),
    ]


def test_conversion_groups_by_encounter_and_bucket(tmp_path):
    for relative in ["FRU/00-10/low.json.br", "FRU/90-100/high.json.br", "M5s/old.json.br"]:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n", encoding="utf-8", newline="\n")
    (tmp_path / "FRU/readme.txt").write_text("", encoding="utf-8")
    discovered = find_dataset_json_files(tmp_path)
    assert len(discovered) == 3
    assert _resolve_input_files([str(tmp_path)]) == sorted(discovered, key=lambda path: str(path).casefold())
    groups = select_training_raw_path_groups(tmp_path)
    assert [(group.directory_name, group.target_count) for group in groups] == [
        ("FRU/90-100", 1), ("FRU/00-10", 1), ("M5s", 1),
    ]
    assert {path for group in groups for path in group.candidates} == set(discovered)


@pytest.mark.parametrize("stage", ["raw", "annotated"])
def test_training_selection_excludes_val_from_stage_root_but_accepts_explicit_val_root(tmp_path, stage):
    training = tmp_path / stage / "FRU/90-100/train.json.br"
    validation = tmp_path / stage / "VAL/FRU/val.json.br"
    for path in (training, validation):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n", encoding="utf-8", newline="\n")

    stage_groups = select_training_raw_path_groups(tmp_path / stage)
    assert [path for group in stage_groups for path in group.primary_paths] == [training]
    val_groups = select_training_raw_path_groups(tmp_path / stage / "VAL")
    assert [path for group in val_groups for path in group.primary_paths] == [validation]


def test_max_files_balances_buckets_and_keeps_fallback_within_bucket(tmp_path):
    for bucket, count in (("90-100", 4), ("00-10", 4), ("40-50", 1)):
        directory = tmp_path / "FRU" / bucket
        directory.mkdir(parents=True)
        for index in range(count):
            (directory / f"fight-{index}.json.br").write_text("{}", encoding="utf-8")

    groups = select_training_raw_path_groups(tmp_path, max_files=5)
    assert [(group.directory_name, group.target_count) for group in groups] == [
        ("FRU/90-100", 2), ("FRU/40-50", 1), ("FRU/00-10", 2),
    ]
    assert all({path.parent.name for path in group.candidates} == {group.directory_name.split("/")[-1]} for group in groups)


@pytest.mark.parametrize("input_root", ["annotated", "annotated/FRU"])
def test_encounter_root_and_stage_root_balance_the_same_buckets(tmp_path, input_root):
    stage_root = tmp_path / "annotated"
    for bucket, count in (("90-100", 100), ("00-10", 10)):
        directory = stage_root / "FRU" / bucket
        directory.mkdir(parents=True)
        for index in range(count):
            (directory / f"fight-{index:03d}.json.br").write_text("{}", encoding="utf-8")

    groups = select_training_raw_path_groups(tmp_path / input_root, max_files=10)
    assert [(group.directory_name, group.target_count) for group in groups] == [
        ("FRU/90-100", 5), ("FRU/00-10", 5),
    ]
    assert all(
        {path.parent.name for path in group.candidates} == {group.directory_name.split("/")[-1]}
        for group in groups
    )


def test_bucket_root_preserves_encounter_and_bucket(tmp_path):
    bucket_root = tmp_path / "annotated" / "FRU" / "90-100"
    bucket_root.mkdir(parents=True)
    for index in range(4):
        (bucket_root / f"fight-{index}.json.br").write_text("{}", encoding="utf-8")

    groups = select_training_raw_path_groups(bucket_root, max_files=2)
    assert [(group.directory_name, group.target_count) for group in groups] == [
        ("FRU/90-100", 2),
    ]


def test_fru_small_quotas_span_buckets_and_larger_quotas_stay_balanced(tmp_path):
    for bucket in PERCENTILE_BUCKETS:
        directory = tmp_path / "FRU" / bucket
        directory.mkdir(parents=True)
        for index in range(20):
            (directory / f"fight-{index:02d}.json.br").write_text("{}", encoding="utf-8")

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
