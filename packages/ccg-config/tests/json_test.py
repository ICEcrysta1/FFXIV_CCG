"""验证 JSON 原子写入和 UTF-8 编码。"""

import pytest
from ccg_config.json import read_json, write_json


def test_write_json_preserves_existing_file_on_failure_and_uses_utf8_lf(tmp_path):
    path = tmp_path / "report.json"
    write_json(path, {"title": "中文报告"})
    data = path.read_bytes()
    assert b"\r\n" not in data
    assert read_json(path)["title"] == "中文报告"
    with pytest.raises(TypeError):
        write_json(path, {"invalid": object()})
    assert path.read_bytes() == data
    assert list(tmp_path.iterdir()) == [path]
