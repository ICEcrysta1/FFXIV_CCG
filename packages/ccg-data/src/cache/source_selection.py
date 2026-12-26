"""按副本均分训练和验证配额，并保留失败文件的补位顺序。"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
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
    return [path for path in paths if path.resolve() == path]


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
    if not discovered:
        return ()
    by_encounter: dict[str, dict[str | None, list[Path]]] = {}
    for source in discovered:
        encounter, bucket = _encounter_and_bucket(data_dir, source)
        by_encounter.setdefault(encounter, {}).setdefault(bucket, []).append(source)

    encounters = sorted(by_encounter)
    quotas = equal_quotas(encounters, max_files) if max_files is not None and max_files > 0 else {}
    groups = []
    for encounter in encounters:
        buckets = {bucket: _group_files(files) for bucket, files in by_encounter[encounter].items()}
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
            selected = evenly_spaced_paths(files, allocation)
            selected_set = set(selected)
            groups.append(RawTrainingPathGroup(
                name, allocation, selected + tuple(path for path in files if path not in selected_set),
            ))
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
    data_dir = validation_stage_root(data_dir)
    validation_root = data_dir / "VAL"
    encounter_names = {path.name for path in validation_root.iterdir() if path.is_dir()} if validation_root.is_dir() else set()
    if not encounter_names:
        raise FileNotFoundError(f"没有验证副本目录：{validation_root}")
    quotas = equal_quotas(sorted(encounter_names), max_files)
    return tuple(
        RawTrainingPathGroup(
            encounter,
            target,
            tuple(sorted(_group_files((validation_root / encounter).glob(f"*{JSON_BROTLI_SUFFIX}")))),
        )
        for encounter, target in quotas.items() if target
    )


def validation_stage_root(data_dir: Path) -> Path:
    """从阶段根或其副本/区间子目录定位独立 VAL 的同级阶段根。"""
    source = Path(data_dir).resolve()
    stage = find_source_stage(source)
    if stage is None:
        raise ValueError(f"validation source must be under raw: {source}")
    return stage
