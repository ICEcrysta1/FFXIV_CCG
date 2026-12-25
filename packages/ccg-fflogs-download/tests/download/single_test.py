"""验证单场下载、事件完整性和输出路径。"""

from threading import Barrier

import pytest
from ccg_config.json_br import read_json_br
from ccg_fflogs_download.api.client import FFLogsV2Client
from ccg_fflogs_download.download import single


@pytest.mark.parametrize("events_only", [True, False])
def test_single_download_resolves_last_fight_and_fetches_full_events(monkeypatch, tmp_path, analysis_meta, events_only):
    client = FFLogsV2Client("id", "secret")
    monkeypatch.setattr(client, "get_report_fights", lambda code: analysis_meta)
    requests = []
    contents_started = Barrier(2, timeout=5)

    def get_events(code, fight, source_id=None, *, require_complete=False):
        if not events_only:
            contents_started.wait()
        requests.append((fight.id, source_id, require_complete))
        return []

    def get_damage(*_args):
        contents_started.wait()
        return {"entries": []}

    monkeypatch.setattr(client, "get_fight_events", get_events)
    monkeypatch.setattr(client, "get_damage_table", get_damage)
    output = tmp_path / "single.json.br"
    single.download_single(
        client, url="https://www.fflogs.com/reports/ABC123?fight=last&source=1",
        report=None, fight_id=0, source_id=None, output=str(output), output_dir="data",
        mode="events-only" if events_only else "default",
    )
    payload = read_json_br(output)
    assert payload["fight_id"] == 33
    assert payload["source_id"] == 1
    assert payload["events_complete"] is True
    assert requests == [(33, None, True)]
    assert ("damage_table" in payload) is not events_only


def test_incomplete_download_does_not_create_output(monkeypatch, tmp_path, analysis_meta):
    client = FFLogsV2Client("id", "secret")
    monkeypatch.setattr(client, "get_report_fights", lambda code: analysis_meta)
    def fail(*args, **kwargs):
        raise RuntimeError("不完整事件")
    monkeypatch.setattr(client, "get_fight_events", fail)
    output = tmp_path / "report.json.br"
    with pytest.raises(RuntimeError, match="不完整事件"):
        single.download_single(
            client, url=None, report="ABC123", fight_id=33, source_id=1,
            mode="events-only", output=str(output), output_dir="data",
        )
    assert not output.exists()


def test_single_download_rejects_plain_json_before_api_request(monkeypatch, tmp_path):
    client = FFLogsV2Client("id", "secret")
    monkeypatch.setattr(client, "get_report_fights", lambda *_args: pytest.fail("must reject before API request"))
    with pytest.raises(ValueError, match=".json.br"):
        single.download_single(
            client, url=None, report="ABC123", fight_id=33, source_id=1,
            output=str(tmp_path / "report.json"), output_dir="data", mode="default",
        )
