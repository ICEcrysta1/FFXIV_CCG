"""复用未变化文件的校验结果；业务兼容性由各流程自己的校验器决定。"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Iterable
from pathlib import Path

from ccg_config.json import read_json, write_json
from ccg_config.versions import FILE_INVENTORY_VERSION

logger = logging.getLogger(__name__)


def _stamp(path: Path) -> list[int] | None:
    """只读文件元数据；替换、改写和删除都会使旧记录失效。"""
    try:
        stat = path.stat()
        return [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_dev, stat.st_ino]
    except OSError:
        return None


class FileInventory:
    """一次加载、批量查验、原子保存的可丢弃索引，不替代正式文件契约。"""

    def __init__(self, path: Path, *, context: object):
        self.path = Path(path)
        # 同一轮使用同一份配置，整份索引只记录一次。
        self._context = json.dumps(context, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        self._entries: dict[str, dict] = {}
        self._dirty = False
        try:
            payload = read_json(self.path)
            if (
                isinstance(payload, dict)
                and payload.get("version") == FILE_INVENTORY_VERSION
                and payload.get("context") == self._context
                and isinstance(payload.get("entries"), dict)
            ):
                self._entries = payload["entries"]
        except FileNotFoundError:
            pass
        except (OSError, ValueError, UnicodeError):
            logger.warning("文件校验索引不可用，将重新校验：%s", self.path)

    @staticmethod
    def snapshot(paths: Iterable[Path]) -> dict[str, list[int] | None]:
        """记录文件状态，供转换发布前核对源文件。"""
        return {os.path.abspath(path): _stamp(Path(path)) for path in paths}

    def check(
        self, key: Path, *, paths: Iterable[Path],
        validate: Callable[[], tuple[object, Iterable[Path]]],
        validate_cached: Callable[[object], bool] | None = None,
    ) -> object:
        """源文件按调用顺序比较，索引内只保存相对文件名。"""
        paths = tuple(paths)
        root = self.path.parent
        name = os.path.relpath(key, root)
        inputs = [_stamp(path) for path in paths]
        entry = self._entries.get(name)
        if (isinstance(entry, dict) and entry.get("inputs") == inputs
                and isinstance(entry.get("files"), dict)
                and all(_stamp(root / path) == stamp for path, stamp in entry["files"].items())
                and "value" in entry
                and (validate_cached is None or validate_cached(entry["value"]))):
            return entry["value"]

        value, extra_paths = validate()
        if inputs != [_stamp(path) for path in paths]:
            return None
        if value:
            files = {os.path.relpath(path, root): _stamp(path) for path in extra_paths}
            self._entries[name] = {"inputs": inputs, "files": files, "value": value}
            self._dirty = True
        elif self._entries.pop(name, None) is not None:
            self._dirty = True
        return value

    def save(self) -> None:
        """索引写入失败只损失加速，不能阻止正常业务处理。"""
        if not self._dirty:
            return
        try:
            write_json(self.path, {
                "version": FILE_INVENTORY_VERSION, "context": self._context, "entries": self._entries,
            })
        except OSError as error:
            logger.warning("无法保存文件校验索引 %s: %s", self.path, error)
        else:
            self._dirty = False

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.save()
