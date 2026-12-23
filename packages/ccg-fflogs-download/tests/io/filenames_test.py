"""验证下载文件名中的报告编号与路径分隔符。"""

import pytest
from ccg_fflogs_download.io.filenames import (
    _build_batch_output_filename,
    _build_output_filename,
)


@pytest.mark.parametrize("report_code", ["../secret", r"..\secret", "report/name", ""])
def test_output_filename_rejects_path_like_report_codes(report_code: str):
    with pytest.raises(ValueError, match="invalid report code"):
        _build_output_filename(report_code, 1, None)


@pytest.mark.parametrize("report_code", ["../secret", r"..\secret", "report/name"])
def test_batch_output_filename_rejects_path_like_report_codes(report_code: str):
    with pytest.raises(ValueError, match="invalid report code"):
        _build_batch_output_filename(report_code, 1, "Player")


def test_batch_output_filename_sanitizes_windows_path_separator():
    filename = _build_batch_output_filename("ABC123", 1, r"Player\Name / Test")

    assert filename == "fflogs_ABC123_f1_Player-Name_-_Test.json.br"
