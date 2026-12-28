"""数据阶段共用的副本/百分位目录约定与路径映射，不负责读写数据。"""

import math
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path

from ccg_config.json_br import JSON_BROTLI_SUFFIX

PERCENTILE_BUCKETS = tuple(f"{lower:02d}-{lower + 10}" for lower in range(90, -1, -10))
DATASET_STAGES = frozenset({"raw", ".cache"})


def equal_quotas(groups: Sequence[str], total: int) -> dict[str, int]:
    """按给定顺序均分，余数从首组起各分一份。"""
    base, remainder = divmod(total, len(groups))
    return {name: base + (index < remainder) for index, name in enumerate(groups)}


def percentile_bucket(percentile: float) -> str:
    """区间左闭右开，最高档包含 100，最低档固定写作 00-10。"""
    if isinstance(percentile, bool) or not isinstance(percentile, (int, float)):
        raise TypeError(f"invalid historical percentile: {percentile!r}")
    if not math.isfinite(percentile) or not 0 <= percentile <= 100:
        raise ValueError(f"invalid historical percentile: {percentile!r}")
    lower = min(int(percentile // 10) * 10, 90)
    return f"{lower:02d}-{lower + 10}"


def percentile_directory(encounter_dir: str | Path, bucket: str) -> Path:
    """在调用方选定的副本目录下构造水平区间目录，不创建目录。"""
    if bucket not in PERCENTILE_BUCKETS:
        raise ValueError(f"invalid percentile bucket: {bucket!r}")
    return Path(encounter_dir) / bucket


def is_validation_path(path: Path) -> bool:
    """识别数据阶段目录下保留的人类对照数据。"""
    return any(stage in DATASET_STAGES and name == "VAL" for stage, name in pairwise(path.parts))


def find_dataset_stage(directory: Path) -> Path | None:
    """从目录向上查找最近的数据阶段根。"""
    return next((path for path in (directory, *directory.parents) if path.name in DATASET_STAGES), None)


def map_dataset_output_path(source_path: str | Path, *, output_root: str | Path) -> Path:
    """保留数据阶段内的相对路径，独立源文件只保留文件名。"""
    source = Path(source_path).resolve()
    source_root = find_dataset_stage(source.parent) or source.parent
    relative = source.relative_to(source_root)
    root = Path(output_root).resolve()
    output = (root / relative).resolve()
    output.relative_to(root)
    return output


def find_dataset_json_files(directory: str | Path) -> list[Path]:
    """递归发现副本和区间下的 Brotli JSON。"""
    return sorted(path for path in Path(directory).rglob(f"*{JSON_BROTLI_SUFFIX}") if path.is_file())
