"""PyTorch 权重、缓存和训练状态的安全读写。"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path, PosixPath, PurePath, PureWindowsPath
from typing import Any

from ccg_config import pt


def stringify_paths(value: Any) -> Any:
    """保存元数据前递归将路径转成字符串，保留张量与容器的原有语义。"""
    if isinstance(value, PurePath):
        return str(value)
    if isinstance(value, dict):
        return {stringify_paths(key): stringify_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [stringify_paths(item) for item in value]
    if isinstance(value, tuple):
        return tuple(stringify_paths(item) for item in value)
    return value


def safe_torch_load(
    path: str | Path,
    *,
    mmap: bool = False,
    map_location: str | Path = "cpu",
) -> Any:
    """以 `weights_only=True` 读取 checkpoint 和编译缓存，兼容旧配置中的路径。"""
    import torch

    # Linux 无法实例化 WindowsPath，读取旧路径时只解析路径文本。
    with torch.serialization.safe_globals([Path, PosixPath, (PureWindowsPath, "pathlib.WindowsPath")]):
        return pt.read_pt(path, torch, map_location=map_location, weights_only=True, mmap=mmap)


def write_pt(path: str | Path, payload: object) -> None:
    """写入与 weights_only 安全读取兼容的协议，写完后才替换目标。"""
    import torch

    pt.write_pt(path, payload, torch, pickle_protocol=2)


def read_checkpoint_metadata(path: Path) -> Mapping[str, object]:
    """只读取 checkpoint 元数据，不加载权重 storage。"""
    # meta 不分配权重，mmap 使目录扫描也不用读完整文件。
    payload = safe_torch_load(path, mmap=True, map_location="meta")
    if not isinstance(payload, Mapping):
        raise TypeError(f"checkpoint must be a mapping: {path}")
    return payload
