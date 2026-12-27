"""项目 YAML 文件的 UTF-8 读写。"""

from collections.abc import Collection, Hashable, Mapping
from pathlib import Path

from yaml.constructor import ConstructorError
from yaml.nodes import MappingNode

import yaml

from . import atomic_path

_MERGE_KEY = object()


def reject_unknown_keys(values: object, allowed: Collection[str], *, section: str) -> None:
    """在配置所属的层级拒绝未声明字段。"""
    if not isinstance(values, Mapping):
        raise TypeError(f"{section} must be a mapping")
    unknown = values.keys() - allowed
    if unknown:
        raise ValueError(f"unknown {section} options: " + ", ".join(sorted(map(str, unknown))))


class _ConfigLoader(yaml.SafeLoader):
    def __init__(self, stream):
        super().__init__(stream)
        self._checked_mappings = set()

    def flatten_mapping(self, node: MappingNode) -> None:
        if node not in self._checked_mappings:
            self._checked_mappings.add(node)
            keys = set()
            # 只检查原有键，保留 YAML 合并默认值时显式键的优先级。
            for key_node, _ in node.value:
                if key_node.tag == "tag:yaml.org,2002:merge":
                    key = _MERGE_KEY
                elif key_node.tag == "tag:yaml.org,2002:value":
                    key = key_node.value
                else:
                    key = self.construct_object(key_node)
                if not isinstance(key, Hashable):
                    continue
                if key in keys:
                    raise ConstructorError(
                        "while constructing a mapping", node.start_mark,
                        f"found duplicate key {key_node.value!r}", key_node.start_mark,
                    )
                keys.add(key)
        super().flatten_mapping(node)


def read_yaml(path: str | Path, *, description: str = "YAML config") -> dict[str, object]:
    """按 UTF-8 读取 YAML，拒绝重复键，空文档表示空映射。"""
    path = Path(path)
    try:
        with path.open(encoding="utf-8") as source:
            payload = yaml.load(source, Loader=_ConfigLoader)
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
