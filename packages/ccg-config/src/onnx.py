"""ONNX 图和会话使用文件路径，以便解析同目录的外部权重。"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import atomic_path

ORT_PROVIDER_CUDA = "CUDAExecutionProvider"


def read_onnx(path: str | Path, load: Callable[..., Any], **kwargs: object) -> Any:
    return load(str(path), **kwargs)


def write_onnx(path: str | Path, model: object, save: Callable[..., None], *args: object, **kwargs: object) -> None:
    with atomic_path(path) as temporary:
        save(model, *args, temporary, **kwargs)
