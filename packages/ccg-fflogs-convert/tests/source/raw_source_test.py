"""原始 JSON 读取和队列释放测试。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from ccg_fflogs_convert.source import raw_source

from scripts.common.json_io import atomic_write_json


def test_convert_raw_file_reads_brotli_json(tmp_path, monkeypatch):
    source = tmp_path / "raw" / "FRU" / "00-10" / "fight.json.br"
    atomic_write_json(source, {
        "source_id": 2, "fight_id": 5, "report_code": "REPORT",
        "fights": [{"id": 5, "name": "FRU"}], "player_name": "Tester",
    })
    backend = SimpleNamespace(close=lambda: None)
    engine = SimpleNamespace(job_tag="black_mage", create_backend=lambda **_kwargs: backend)
    monkeypatch.setattr(raw_source, "load_job_project_config", lambda _job: object())
    monkeypatch.setattr(raw_source, "build_skill_book", lambda _config: object())
    seen = {}

    def convert(payload, **kwargs):
        seen.update(payload=payload, kwargs=kwargs)
        return {"converted": True}, {}

    monkeypatch.setattr(raw_source, "convert_report_to_training_payload", convert)
    assert raw_source.convert_raw_file(source, job_tag="black_mage", engine=engine) == ({"converted": True}, {})
    assert seen["payload"]["fight_id"] == 5
    assert seen["kwargs"]["encounter_name"] == "FRU"


@pytest.mark.parametrize("fails", [False, True])
def test_raw_source_releases_only_its_queue_and_keeps_full_history(tmp_path, monkeypatch, fails):
    source = tmp_path / "fight.json.br"
    atomic_write_json(source, {"source_id": 2})
    engine = SimpleNamespace(job_tag="black_mage")
    closed = []
    backend = SimpleNamespace(close=lambda: closed.append(True))

    def create_backend(**kwargs):
        assert kwargs == {"max_history": None}
        return backend

    def convert(_payload, **kwargs):
        assert kwargs["backend"] is backend
        if fails:
            raise ValueError("conversion failed")
        return {"converted": True}, {}

    engine.create_backend = create_backend
    monkeypatch.setattr(raw_source, "load_job_project_config", lambda _job: object())
    monkeypatch.setattr(raw_source, "build_skill_book", lambda _config: object())
    monkeypatch.setattr(raw_source, "convert_report_to_training_payload", convert)
    if fails:
        with pytest.raises(ValueError, match="conversion failed"):
            raw_source.convert_raw_file(source, job_tag="black_mage", engine=engine)
    else:
        assert raw_source.convert_raw_file(source, job_tag="black_mage", engine=engine) == ({"converted": True}, {})
    assert closed == [True]
