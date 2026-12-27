"""PyTorch 文件读取的安全边界测试。"""

from __future__ import annotations

import pickle
from pathlib import Path, PureWindowsPath

import pytest
import torch
from ccg_kernels.pytorch.serialization import safe_torch_load, stringify_paths, write_pt

_EXECUTED: list[bool] = []


def _unsafe_constructor() -> None:
    _EXECUTED.append(True)


class _MaliciousPayload:
    def __reduce__(self):
        return _unsafe_constructor, ()


def test_safe_torch_load_rejects_executable_pickle(tmp_path: Path):
    checkpoint_path = tmp_path / "malicious.pt"
    write_pt(checkpoint_path, _MaliciousPayload())

    with pytest.raises(pickle.UnpicklingError):
        safe_torch_load(checkpoint_path)

    assert _EXECUTED == []


def test_stringify_paths_preserves_tensors_and_container_types(tmp_path: Path):
    weight = torch.ones(2)
    original = {"config": {"root": tmp_path}, "paths": [PureWindowsPath("C:/data")], "values": (tmp_path, weight)}

    saved = stringify_paths(original)
    checkpoint_path = tmp_path / "portable.pt"
    write_pt(checkpoint_path, saved)
    loaded = safe_torch_load(checkpoint_path)

    assert saved["values"][1] is weight
    assert original["config"]["root"] == tmp_path
    assert loaded["config"]["root"] == str(tmp_path)
    assert loaded["paths"] == ["C:\\data"]
    assert isinstance(loaded["values"], tuple)
    torch.testing.assert_close(loaded["values"][1], weight)
