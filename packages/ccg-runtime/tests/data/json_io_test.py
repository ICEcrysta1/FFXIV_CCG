"""验证 JSON 原子写入、Brotli 压缩和异常输入。"""

import json

import pytest
from ccg_runtime.data.json_io import atomic_write_json, read_json, read_json_bytes


def test_write_json_preserves_existing_file_on_failure_and_uses_utf8_lf(tmp_path):
    path = tmp_path / "report.json"
    atomic_write_json(path, {"title": "中文报告"})
    data = path.read_bytes()
    assert b"\r\n" not in data
    assert json.loads(data)["title"] == "中文报告"
    with pytest.raises(TypeError):
        atomic_write_json(path, {"invalid": object()})
    assert path.read_bytes() == data
    assert list(tmp_path.glob("*.tmp")) == []


def test_brotli_json_roundtrip_and_rejects_plain_dataset_input(tmp_path):
    path = tmp_path / "report.json.br"
    payload = {"title": "中文报告", "events": [{"timestamp": 123, "type": "cast"}]}
    atomic_write_json(path, payload)
    assert read_json(path) == payload
    assert read_json_bytes(path).startswith(b'{"title":')
    with pytest.raises(ValueError, match="expected .json.br"):
        read_json(tmp_path / "report.json")

    original = path.read_bytes()
    with pytest.raises(ValueError):
        atomic_write_json(path, {"invalid": float("nan")})
    assert path.read_bytes() == original
    assert list(tmp_path.glob("*.tmp")) == []
