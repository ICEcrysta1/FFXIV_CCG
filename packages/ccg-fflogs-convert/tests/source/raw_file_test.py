"""原始 JSON 读取和报告参数解析测试。"""

from __future__ import annotations

from types import SimpleNamespace

from ccg_config.json_br import write_json_br
from ccg_fflogs_convert.source import raw_file


def test_convert_raw_file_reads_brotli_json(tmp_path, monkeypatch):
    source = tmp_path / "raw" / "FRU" / "00-10" / "fight.json.br"
    write_json_br(source, {
        "source_id": 2, "fight_id": 5, "report_code": "REPORT",
        "fights": [{"id": 5, "name": "FRU"}], "player_name": "Tester",
    })
    engine = SimpleNamespace(job_tag="black_mage")
    seen = {}

    def convert(payload, **kwargs):
        seen.update(payload=payload, kwargs=kwargs)
        return {"converted": True}, {}

    monkeypatch.setattr(raw_file, "convert_report_to_training_payload", convert)
    assert raw_file.convert_raw_file(source, job_tag="black_mage", engine=engine) == ({"converted": True}, {})
    assert seen["payload"]["fight_id"] == 5
    assert seen["kwargs"]["engine"] is engine
    assert seen["kwargs"]["encounter_name"] == "FRU"
