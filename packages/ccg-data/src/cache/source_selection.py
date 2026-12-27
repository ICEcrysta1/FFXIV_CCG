"""按副本均分训练和验证配额，并保留失败文件的补位顺序。"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

from ccg_config.json_br import JSON_BROTLI_SUFFIX
from ccg_runtime.data.layout import (
    DATASET_STAGES,
    PERCENTILE_BUCKETS,
    equal_quotas,
    find_dataset_json_files,
    find_source_stage,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RawTrainingPathGroup:
    """一个副本/区间的目标有效文件数和有序 JSON 候选。"""

    directory_name: str
    target_count: int
    candidates: tuple[Path, ...]

    @property
    def primary_paths(self) -> tuple[Path, ...]:
        """返回首轮文件，剩余候选用于失败补位。"""
        return self.candidates[: self.target_count]

    def select(self, valid: Callable[[Path], bool]) -> list[Path]:
        """只校验到本组配额满足为止。"""
        return list(islice(filter(valid, self.candidates), self.target_count))


def _encounter_and_bucket(root: Path, source: Path) -> tuple[str, str | None]:
    relative = source.relative_to(root).parts
    if root.name in PERCENTILE_BUCKETS:
        return root.parent.name, root.name
    if root.name not in DATASET_STAGES and len(relative) >= 2 and relative[0] in PERCENTILE_BUCKETS:
        return root.name, relative[0]
    if len(relative) == 1:
        return root.name or str(root), None
    encounter = relative[0]
    bucket = relative[1] if len(relative) >= 3 and relative[1] in PERCENTILE_BUCKETS else None
    return encounter, bucket


def _group_files(paths: Iterable[Path]) -> list[Path]:
    """根目录已解析，只计入本组的真实文件，避免软链接跨组或重复占用配额。"""
    return [path for path in paths if path.is_file() and path.resolve() == path]


def evenly_spaced_paths(files: list[Path], count: int) -> tuple[Path, ...]:
    """把有序候选分成等长区间，各取中点。"""
    return tuple(files[(2 * index + 1) * len(files) // (2 * count)] for index in range(count))


def _balanced_allocations(sizes: list[int], target: int) -> list[int]:
    """同副本各区间尽量均分，输入不足的区间不占用空配额。"""
    if target >= sum(sizes):
        return sizes[:]
    allocations = [0] * len(sizes)
    available = [index for index, size in enumerate(sizes) if size > 0]
    if 0 < target < len(available):
        positions = (
            [round((len(available) - 1) / 2)]
            if target == 1 else [
                round(index * (len(available) - 1) / (target - 1))
                for index in range(target)
            ]
        )
        for position in positions:
            allocations[available[position]] = 1
        return allocations
    remaining = target
    while remaining:
        for index, size in enumerate(sizes):
            if allocations[index] < size and remaining:
                allocations[index] += 1
                remaining -= 1
    return allocations


def select_training_raw_path_groups(
    data_dir: Path,
    max_files: int | None = None,
) -> tuple[RawTrainingPathGroup, ...]:
    """先按副本均分总额，再按已有区间均分。失败只在同区间补位。"""
    data_dir = Path(data_dir).resolve()
    stage = find_source_stage(data_dir)
    if stage is not None and data_dir.is_relative_to(stage / "VAL"):
        raise ValueError(f"训练输入不能指向验证目录：{data_dir}")
    discovered = find_dataset_json_files(data_dir)
    if data_dir.name in DATASET_STAGES:
        discovered = [
            source for source in discovered
            if source.relative_to(data_dir).parts[0] != "VAL"
        ]
    by_encounter: dict[str, dict[str | None, list[Path]]] = {}
    for source in _group_files(discovered):
        encounter, bucket = _encounter_and_bucket(data_dir, source)
        by_encounter.setdefault(encounter, {}).setdefault(bucket, []).append(source)

    if not by_encounter:
        return ()
    encounters = sorted(by_encounter)
    quotas = equal_quotas(encounters, max_files) if max_files is not None and max_files > 0 else {}
    groups = []
    for encounter in encounters:
        buckets = by_encounter[encounter]
        ordered_buckets = sorted(
            buckets,
            key=lambda bucket: (bucket is None, PERCENTILE_BUCKETS.index(bucket) if bucket is not None else 0),
        )
        bucket_sizes = [len(buckets[bucket]) for bucket in ordered_buckets]
        available = sum(bucket_sizes)
        encounter_target = quotas.get(encounter, available)
        if encounter_target > available:
            raise FileNotFoundError(f"训练副本原始日志不足：{encounter}: {available}/{encounter_target}")
        bucket_targets = _balanced_allocations(bucket_sizes, encounter_target)
        for bucket, allocation in zip(ordered_buckets, bucket_targets, strict=True):
            name = encounter if bucket is None else f"{encounter}/{bucket}"
            files = buckets[bucket]
            primary = evenly_spaced_paths(files, allocation)
            groups.append(RawTrainingPathGroup(name, allocation, tuple(dict.fromkeys((*primary, *files)))))
    logger.info(
        "按副本/区间选择 JSON: %s",
        ", ".join(f"{group.directory_name}={group.target_count}" for group in groups),
    )
    return tuple(groups)


def select_training_raw_paths(data_dir: Path, max_files: int | None = None) -> list[Path]:
    """按副本和区间配额选择首轮训练文件。"""
    return [
        path
        for group in select_training_raw_path_groups(data_dir, max_files)
        for path in group.primary_paths
    ]


def select_validation_raw_path_groups(
    data_dir: Path, max_files: int,
) -> tuple[RawTrainingPathGroup, ...]:
    """按验证副本固定均分配额；只从各自 VAL 目录补位，不跨副本。"""
    if isinstance(max_files, bool) or not isinstance(max_files, int) or max_files < 1:
        raise ValueError("validation max_files must be a positive integer")
    source = Path(data_dir).resolve()
    stage = find_source_stage(source)
    if stage is None:
        raise ValueError(f"validation source must be under raw: {source}")
    validation_root = stage / "VAL"
    by_encounter: dict[str, list[Path]] = {}
    for path in _group_files(sorted(validation_root.glob(f"*/*{JSON_BROTLI_SUFFIX}"))):
        by_encounter.setdefault(path.parent.name, []).append(path)
    if not by_encounter:
        raise FileNotFoundError(f"没有验证副本日志：{validation_root}")
    if max_files < len(by_encounter):
        raise ValueError(f"validation_files={max_files} 小于验证副本数 {len(by_encounter)}")
    quotas = equal_quotas(sorted(by_encounter), max_files)
    return tuple(
        RawTrainingPathGroup(f"VAL/{encounter}", target, tuple(by_encounter[encounter]))
        for encounter, target in quotas.items()
    )
