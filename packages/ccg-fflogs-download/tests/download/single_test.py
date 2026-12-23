"""验证单场下载、事件完整性和输出路径。"""

from types import SimpleNamespace

import pytest
from ccg_fflogs_download import FFLogsV2Client
from ccg_fflogs_download.download import single

from scripts.common.json_io import read_json


@pytest.mark.parametrize("events_only", [True, False])
def test_single_download_resolves_last_fight_and_fetches_full_events(monkeypatch, tmp_path, analysis_meta, events_only):
    client = FFLogsV2Client("id", "secret")
    monkeypatch.setattr(client, "get_report_fights", lambda code: analysis_meta)
    requests = []
    def get_events(code, fight, source_id=None, *, require_complete=False):
        requests.append((fight.id, source_id, require_complete))
        return []
    monkeypatch.setattr(client, "get_fight_events", get_events)
    monkeypatch.setattr(client, "get_damage_table", lambda *args: {"entries": []})
    output = tmp_path / "single.json.br"
    args = SimpleNamespace(url="https://www.fflogs.com/reports/ABC123?fight=last&source=1",
                           report=None, fight=None, source=None, events_only=events_only,
                           damage_only=False, output=str(output), output_dir=None)
    single._cmd_single(client, args)
    payload = read_json(output)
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
    args = SimpleNamespace(url=None, report="ABC123", fight=33, source=1,
                           events_only=True, damage_only=False, output=str(output), output_dir=None)
    with pytest.raises(RuntimeError, match="不完整事件"):
        single._cmd_single(client, args)
    assert not output.exists()


def test_single_download_rejects_plain_json_before_api_request(monkeypatch, tmp_path):
    client = FFLogsV2Client("id", "secret")
    monkeypatch.setattr(client, "get_report_fights", lambda *_args: pytest.fail("must reject before API request"))
    args = SimpleNamespace(
        url=None, report="ABC123", fight=33, source=1,
        output=str(tmp_path / "report.json"),
    )
    with pytest.raises(ValueError, match=".json.br"):
        single._cmd_single(client, args)
