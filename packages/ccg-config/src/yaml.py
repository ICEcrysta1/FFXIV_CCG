"""项目 YAML 文件的 UTF-8 读写。"""

from pathlib import Path

import yaml

from . import atomic_path


def read_yaml(path: str | Path, *, description: str = "YAML config") -> dict[str, object]:
    """按 UTF-8 读取 YAML，空文档表示空映射。"""
    path = Path(path)
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"{description} not found: {path}") from exc
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise TypeError(f"{description} must be a mapping: {path}")
    return payload


def write_yaml(path: str | Path, payload: object) -> None:
    with atomic_path(path) as temporary, temporary.open("w", encoding="utf-8", newline="\n") as stream:
        yaml.safe_dump(payload, stream, allow_unicode=True, sort_keys=False)
