"""验证 FFLogs 报告链接解析。"""

from ccg_fflogs_download.io.urls import parse_fflogs_url


def test_parse_fflogs_url_keeps_alphanumeric_report_code():
    parsed = parse_fflogs_url(
        "https://www.fflogs.com/reports/ABC123?fight=4&source=9"
    )

    assert parsed["report_code"] == "ABC123"
    assert parsed["fight_id"] == 4
    assert parsed["source_id"] == 9


def test_parse_fflogs_url_ignores_non_numeric_source_id():
    parsed = parse_fflogs_url(
        "https://www.fflogs.com/reports/ABC123?fight=4&source=bad"
    )

    assert parsed == {"report_code": "ABC123", "fight_id": 4}
