"""Brotli 压缩的 JSON 数据集。"""

import json
from pathlib import Path

import brotli
from ccg_config import atomic_path

JSON_BROTLI_SUFFIX = ".json.br"


def is_brotli_json(path: str | Path) -> bool:
    return Path(path).name.lower().endswith(JSON_BROTLI_SUFFIX)


def read_json_br(path: str | Path, *, raw: bool = False) -> object:
    """标注复用时用原始字节比较前缀，避免重复解析整场事件。"""
    if not is_brotli_json(path):
        raise ValueError(f"expected {JSON_BROTLI_SUFFIX} dataset file: {path}")
    try:
        content = brotli.decompress(Path(path).read_bytes())
    except brotli.error as error:
        raise ValueError(f"invalid Brotli JSON: {path}") from error
    return content if raw else json.loads(content)


def write_json_br(path: str | Path, payload: object) -> None:
    # 标注在原对象末尾追加 analysis，保留字段顺序才能沿用字节前缀校验。
    if not is_brotli_json(path):
        raise ValueError(f"expected {JSON_BROTLI_SUFFIX} dataset file: {path}")
    content = payload if isinstance(payload, bytes) else json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    with atomic_path(path) as temporary:
        temporary.write_bytes(brotli.compress(content, quality=3))
