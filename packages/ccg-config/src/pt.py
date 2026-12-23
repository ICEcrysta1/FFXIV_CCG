"""PT 文件读写，张量序列化由调用方提供。"""

from pathlib import Path
from typing import Any

from ccg_config import atomic_path


def read_pt(path: str | Path, codec, **kwargs: object) -> Any:
    # mmap 读取需要文件路径，不能先读成字节。
    return codec.load(Path(path), **kwargs)


def write_pt(path: str | Path, payload: object, codec, **kwargs: object) -> None:
    # 传文件流，避免随机临时文件名进入 ZIP 目录并改变相同权重的文件哈希。
    with atomic_path(path) as temporary, temporary.open("wb") as stream:
        codec.save(payload, stream, **kwargs)
