"""验证 Brotli 数据集压缩和异常输入。"""

import pytest
from ccg_config.json_br import read_json_br, write_json_br


def test_brotli_json_roundtrip_and_rejects_plain_dataset_input(tmp_path):
    path = tmp_path / "report.json.br"
    payload = {"title": "中文报告", "events": [{"timestamp": 123, "type": "cast"}]}
    write_json_br(path, payload)
    assert read_json_br(path) == payload
    assert read_json_br(path, raw=True).startswith(b'{"title":')
    with pytest.raises(ValueError, match="expected .json.br"):
        read_json_br(tmp_path / "report.json")

    original = path.read_bytes()
    with pytest.raises(ValueError):
        write_json_br(path, {"invalid": float("nan")})
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]
