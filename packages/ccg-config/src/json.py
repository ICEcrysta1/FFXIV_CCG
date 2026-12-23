"""UTF-8 JSON 文件与部署证据哈希。"""

import hashlib
import json
from pathlib import Path

from ccg_config import atomic_path


def read_json(path: str | Path) -> object:
    path = Path(path)
    with path.open(encoding="utf-8") as stream:
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in stream]
        return json.load(stream)


def _json_bytes(payload: object) -> bytes:
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
    return (text + "\n").encode("utf-8")


def json_payload_sha256(payload: object) -> str:
    """部署证据文件名使用与 JSON 落盘完全相同的字节。"""
    return hashlib.sha256(_json_bytes(payload)).hexdigest()


def write_json(path: str | Path, payload: object) -> None:
    with atomic_path(path) as temporary:
        temporary.write_bytes(_json_bytes(payload))


def write_json_line(path: str | Path, payload: object, *, append: bool) -> None:
    """每次写入一条完整的 JSONL 记录。"""
    path = Path(path)
    line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a" if append else "w", encoding="utf-8", newline="\n") as stream:
        stream.write(line + "\n")
