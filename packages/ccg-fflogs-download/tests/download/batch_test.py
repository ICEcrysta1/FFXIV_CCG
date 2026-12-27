"""验证批量下载的分桶配额、分区、数据源和本地报告复用。"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from decimal import Decimal
from os import utime
from pathlib import Path
from threading import Barrier, Event
from types import SimpleNamespace

import pytest
from ccg_config.json_br import read_json_br, write_json_br
from ccg_fflogs_download.api.client import FFLogsV2Client
from ccg_fflogs_download.contracts.rankings import HistoricalReport
from ccg_fflogs_download.download import batch
from ccg_fflogs_download.download.sampling import (
    _allocate_percentile_quotas,
    _iter_historical_reports,
)

SELECTION = {"encounter_id": 1079, "spec_name": "BlackMage", "partition": None, "bracket": 0, "metric": "rdps"}


def _stub_report_download(monkeypatch, client, meta):
    monkeypatch.setattr(
        client, "get_report_fights",
        lambda code: replace(meta, code=code),
    )
    monkeypatch.setattr(client, "get_damage_table", lambda *args: {"entries": []})
    monkeypatch.setattr(client, "get_fight_events", lambda *args, **kwargs: [])


def _record(code, percentile, name="Player"):
    return HistoricalReport(code, 33, name, 123, percentile, 1, 7.5, True)


@pytest.mark.parametrize("mode", ["events-only", "default", "damage-only"])
def test_stratified_download_saves_full_analysis_context(monkeypatch, tmp_path, analysis_meta, mode):
    client = FFLogsV2Client("id", "secret")
    _stub_report_download(monkeypatch, client, analysis_meta)
    requests = []
    def get_events(code, fight, source_id=None, *, require_complete=False):
        requests.append((source_id, require_complete))
        return []
    monkeypatch.setattr(client, "get_fight_events", get_events)
    result = batch._stratified_batch_download(
        client, [_record("ABC123", 95)], {"90-100": 1}, str(tmp_path), mode,
        selection=SELECTION,
    )
    assert result["success"] == 1
    assert result["counts"] == {"90-100": 1}
    payload = read_json_br(next(tmp_path.rglob("*.json.br")))
    assert payload["source_id"] == 1
    assert payload["lang"] == "cn"
    assert payload["events_complete"] is (mode != "damage-only")
    assert requests == ([] if mode == "damage-only" else [(None, True)])


@pytest.mark.parametrize("needs_details", [False, True])
def test_batch_download_resolves_player_from_fight_metadata(monkeypatch, tmp_path, analysis_meta, needs_details):
    client = FFLogsV2Client("id", "secret")
    _stub_report_download(monkeypatch, client, analysis_meta)
    if needs_details:
        same_name_in_other_fight = {
            **analysis_meta.report["friendlies"][0], "id": 7, "name": "Player", "fights": [{"id": 34}],
        }
        analysis_meta.report["friendlies"][0]["name"] = "Reported Name"
        analysis_meta.report["friendlies"].append(same_name_in_other_fight)
    queries = []

    def query(gql):
        queries.append(gql)
        return {"reportData": {"report": {"playerDetails": {"data": {"dps": [{"id": 1, "name": "Player"}]}}}}}

    monkeypatch.setattr(client, "query", query)
    batch._stratified_batch_download(
        client, [_record("ABC123", 95)], {"90-100": 1}, tmp_path, "events-only", selection=SELECTION,
    )

    assert len(queries) == int(needs_details)
    if needs_details:
        assert "playerDetails(fightIDs: [33])" in queries[0]
        assert "masterData" not in queries[0]
    payload = read_json_br(next(tmp_path.rglob("*.json.br")))
    assert payload["source_id"] == 1
    assert "playerDetails" not in payload


def test_stratified_download_saves_bucket_metadata_and_replaces_failed_candidate(monkeypatch, tmp_path, analysis_meta):
    client = FFLogsV2Client("id", "secret")
    _stub_report_download(monkeypatch, client, analysis_meta)

    def events(code, *args, **kwargs):
        if code == "FAIL":
            raise RuntimeError("报告不可用")
        return []

    monkeypatch.setattr(client, "get_fight_events", events)
    records = [_record("FAIL", 95), _record("TOP", 100), _record("TOP", 100)]
    records += [_record(f"R{lower}", lower) for lower in range(80, -1, -10)]
    result = batch._stratified_batch_download(client, records, _allocate_percentile_quotas(10), str(tmp_path), "events-only", selection=SELECTION)
    assert result["success"] == 10
    assert result["failed"] == 1
    assert set(result["counts"].values()) == {1}
    assert len(list(tmp_path.rglob("*.json.br"))) == 10
    for path in tmp_path.rglob("*.json.br"):
        payload = read_json_br(path)
        assert payload["ranking"]["percentile_bucket"] == path.parent.name
        assert payload["ranking"]["metric"] == "rdps"
        assert payload["ranking"]["timeframe"] == "historical"
        assert payload["events_complete"] is True
    assert not list(tmp_path.rglob("*FAIL*"))


def test_complete_quotas_stop_before_requesting_another_candidate(monkeypatch, tmp_path, analysis_meta):
    client = FFLogsV2Client("id", "secret")
    _stub_report_download(monkeypatch, client, analysis_meta)
    closed = Event()

    def candidates():
        try:
            yield _record("FIRST", 95)
            pytest.fail("配额完成后不应继续请求历史候选")
        finally:
            closed.set()

    result = batch._stratified_batch_download(client, candidates(), {"90-100": 1}, str(tmp_path), selection=SELECTION)
    assert result["counts"] == {"90-100": 1}
    assert closed.is_set()
    assert read_json_br(next(tmp_path.rglob("*.json.br")))["report_code"] == "FIRST"


def test_batch_replaces_one_completed_slot_while_other_nine_are_running(monkeypatch, tmp_path, analysis_meta):
    client = FFLogsV2Client("id", "secret")
    _stub_report_download(monkeypatch, client, analysis_meta)
    original_metadata = client.get_report_fights
    first_ten_started = Barrier(10, timeout=5)
    next_started = Event()
    first_path = tmp_path / "90-100" / batch._build_batch_output_filename("R0", 33, "Player")

    def metadata(code, **kwargs):
        if code == "R10":
            assert first_path.is_file()
            next_started.set()
        else:
            first_ten_started.wait()
            if code != "R0":
                assert next_started.wait(5)
        return original_metadata(code, **kwargs)

    monkeypatch.setattr(client, "get_report_fights", metadata)
    result = batch._stratified_batch_download(
        client, (_record(f"R{index}", 95) for index in range(11)), {"90-100": 11},
        tmp_path, "events-only", selection=SELECTION,
    )

    assert result["success"] == 11 and result["failed"] == 0


def test_batch_keeps_first_same_bucket_backup_while_slot_is_reserved(monkeypatch, tmp_path, analysis_meta):
    client = FFLogsV2Client("id", "secret")
    _stub_report_download(monkeypatch, client, analysis_meta)
    original_metadata = client.get_report_fights
    other_bucket_started = Event()

    def metadata(code, **kwargs):
        if code == "FAIL":
            assert other_bucket_started.wait(5)
            raise RuntimeError("报告不可用")
        if code == "LOW":
            other_bucket_started.set()
        return original_metadata(code, **kwargs)

    monkeypatch.setattr(client, "get_report_fights", metadata)
    result = batch._stratified_batch_download(
        client, [_record("FAIL", 95), _record("FIRST", 95), _record("SECOND", 95), _record("LOW", 5)],
        {"90-100": 1, "00-10": 1}, tmp_path, "events-only", selection=SELECTION,
    )

    assert result["success"] == 2 and result["failed"] == 1
    assert {read_json_br(path)["report_code"] for path in tmp_path.rglob("*.json.br")} == {"FIRST", "LOW"}


def test_batch_uses_distinct_characters_before_repeating_one_bucket(tmp_path, analysis_meta):
    def rank(code):
        return {"report": {"code": code, "fightID": 33}, "spec": "BlackMage",
                "historicalPercent": 95, "amount": 100}

    selected = []

    def metadata(code, **kwargs):
        name = "First" if code.startswith("FIRST") else "Second"
        selected.append((code, name))
        friendlies = [{**actor, "name": name} for actor in analysis_meta.report["friendlies"]]
        return replace(analysis_meta, code=code, report={**analysis_meta.report, "friendlies": friendlies})

    client = SimpleNamespace(
        _cancelled=False, server_region=None, get_report_fights=metadata,
        get_fight_events=lambda *args, **kwargs: [],
        get_encounter_rankings=lambda *args, **kwargs: {
            "rankings": [
                {"name": "First", "lodestoneID": 1},
                {"name": "Second", "lodestoneID": 2},
            ],
            "hasMorePages": False,
        },
        get_character_history=lambda lodestone_id, *args, **kwargs: {
            "id": lodestone_id,
            "name": "First" if lodestone_id == 1 else "Second",
            "encounterRankings": {"ranks": (
                [rank("FIRST1"), rank("FIRST2"), rank("FIRST3")]
                if lodestone_id == 1 else [rank("SECOND1")]
            )},
        },
    )
    reports = _iter_historical_reports(
        client, 1079, spec_name="BlackMage", metric="rdps",
    )
    result = batch._stratified_batch_download(
        client, reports, {"90-100": 2}, tmp_path, "events-only", selection=SELECTION,
    )
    assert result["counts"] == {"90-100": 2}
    assert sorted(selected) == [("FIRST1", "First"), ("SECOND1", "Second")]


def test_anonymous_and_duplicate_records_do_not_fill_quota(monkeypatch, tmp_path, analysis_meta):
    client = FFLogsV2Client("id", "secret")
    _stub_report_download(monkeypatch, client, analysis_meta)
    records = [_record("PRIVATE", 95, "Anonymous"), _record("a:DfrP27RKwgqBkQGA", 95, "Masked"),
               _record("PUBLIC", 95), _record("PUBLIC", 95)]
    result = batch._stratified_batch_download(client, records, {"90-100": 2}, str(tmp_path), selection=SELECTION)
    assert result["counts"] == {"90-100": 1}
    assert result["anonymous"] == 2
    assert len(list(tmp_path.rglob("*.json.br"))) == 1


def test_incomplete_existing_file_does_not_count_and_survives_failed_replacement(monkeypatch, tmp_path, analysis_meta):
    client = FFLogsV2Client("id", "secret")
    _stub_report_download(monkeypatch, client, analysis_meta)
    directory = tmp_path / "90-100"
    directory.mkdir()
    output = directory / "fflogs_ABC123_f33_Player.json.br"
    original = {"events_complete": False}
    write_json_br(output, original)
    def fail(*args, **kwargs):
        raise RuntimeError("不完整事件")
    monkeypatch.setattr(client, "get_fight_events", fail)
    result = batch._stratified_batch_download(client, [_record("ABC123", 95)], {"90-100": 1}, str(tmp_path), selection=SELECTION)
    assert result["counts"] == {"90-100": 0}
    assert result["failed"] == 1
    assert read_json_br(output) == original


def test_missing_bucket_does_not_borrow_surplus_from_another(monkeypatch, tmp_path, capsys, analysis_meta):
    client = FFLogsV2Client("id", "secret")
    _stub_report_download(monkeypatch, client, analysis_meta)
    result = batch._stratified_batch_download(
        client, [_record("TOP1", 95), _record("TOP2", 95)],
        {"90-100": 1, "00-10": 1}, str(tmp_path),
        selection=SELECTION,
    )
    assert result["counts"] == {"90-100": 1, "00-10": 0}
    assert [read_json_br(path)["report_code"] for path in tmp_path.rglob("*.json.br")] == ["TOP1"]
    assert "00-10: 0/1" in capsys.readouterr().out


@pytest.mark.parametrize("partition", [None, 25])
def test_download_batch_uses_api_default_or_explicit_partition(monkeypatch, tmp_path, partition):
    monkeypatch.setenv("FFXIV_JOB_TAG", "machinist")
    client = FFLogsV2Client("id", "secret", server_region="CN")
    validation_client = FFLogsV2Client("id", "secret", server_region="NA")
    monkeypatch.setattr(client, "get_encounter_details", lambda encounter: {
        "name": "Futures Rewritten", "zone": {"partitions": [{"id": 1}, {"id": 25}]},
    })
    calls = []
    def discover(*args, **kwargs):
        calls.append(kwargs)
        return []
    monkeypatch.setattr(batch, "_iter_historical_reports", discover)
    batch.download_batch(
        client, validation_client, encounter=1079, count=200, partition=partition,
        spec_name=None, metric="rdps", bracket=0, max_pages=10,
        output=tmp_path / "raw/FRU", mode="events-only",
    )
    assert calls[0]["partition"] == partition
    assert [call["spec_name"] for call in calls] == ["Machinist", "Machinist"]
    assert all("server_region" not in call for call in calls)
    assert "partitions" not in calls[0]
    assert "history_partition" not in calls[0]
    assert (tmp_path / "raw/FRU/00-10").is_dir()
    assert (tmp_path / "raw/FRU/90-100").is_dir()
    assert (tmp_path / "raw/VAL/FRU").is_dir()
    assert not (tmp_path / "raw/VAL/FRU/90-100").exists()


def test_download_batch_rejects_output_outside_raw_before_api_call(monkeypatch, tmp_path):
    client = FFLogsV2Client("id", "secret", server_region="CN")
    monkeypatch.setattr(client, "get_encounter_details", lambda *args: pytest.fail("无效路径不应请求 API"))
    with pytest.raises(ValueError, match="raw/<副本>"):
        batch.download_batch(
            client, FFLogsV2Client("id", "secret", server_region="NA"),
            encounter=1079, count=200, output=tmp_path / "FRU", spec_name="BlackMage",
            metric="rdps", partition=None, bracket=0, max_pages=10, mode="events-only",
        )


def test_download_batch_rejects_mismatched_data_sources():
    with pytest.raises(ValueError, match="CN 训练与 NA 验证"):
        batch.download_batch(
            FFLogsV2Client("id", "secret", server_region="NA"),
            FFLogsV2Client("id", "secret", server_region="CN"),
            encounter=1079, count=200, output=Path("raw/FRU"), spec_name="BlackMage",
            metric="rdps", partition=None, bracket=0, max_pages=10, mode="events-only",
        )


def test_download_batch_uses_configured_validation_ratio(monkeypatch, tmp_path):
    monkeypatch.setenv("FFXIV_JOB_TAG", "machinist")
    client = FFLogsV2Client("id", "secret", server_region="CN")
    validation_client = FFLogsV2Client("id", "secret", server_region="NA")
    monkeypatch.setattr(client, "get_encounter_details", lambda encounter: {"name": "FRU"})
    calls = []
    monkeypatch.setattr(batch, "_iter_historical_reports", lambda *args, **kwargs: [])

    def download(_client, _reports, quotas, output, _mode, **kwargs):
        calls.append((_client.server_region, quotas, Path(output), kwargs))

    monkeypatch.setattr(batch, "_stratified_batch_download", download)
    for ratio, count, expected in (("0.10", 200, 20), ("0.10", 203, 21),
                                   ("0.07", 100, 7), ("0.20", 203, 41)):
        monkeypatch.setattr(batch, "load_validation_ratio", lambda ratio=ratio: Decimal(ratio))
        calls.clear()
        batch.download_batch(
            client, validation_client, encounter=1079, count=count, partition=None,
            spec_name="BlackMage", metric="rdps", bracket=0, max_pages=10,
            output=tmp_path / "raw/FRU", mode="events-only",
        )
        assert calls[0][0] == "CN"
        assert sum(calls[0][1].values()) == count
        assert calls[0][2] == tmp_path / "raw/FRU"
        assert calls[1] == (
            "NA", {"90-100": expected}, tmp_path / "raw/VAL/FRU",
            {"bucket_directories": False, "selection": SELECTION},
        )


@pytest.mark.parametrize("alias,encounter_id", [
    ("FRU", 1079), ("65", 1079),
])
def test_named_batch_resolves_encounter_and_output_directory(monkeypatch, tmp_path, alias, encounter_id):
    monkeypatch.setattr(batch, "load_policy_config", lambda: {
        "raw_data_dir": str(tmp_path / "raw"),
    })
    assert batch.resolve_batch_target(alias) == (encounter_id, tmp_path / "raw/FRU")


@pytest.mark.parametrize("change", [{"spec_name": "Machinist"}, {"encounter_id": 98}, {"partition": 25}, {"bracket": 1}])
def test_download_quota_rejects_reports_from_other_queries(monkeypatch, tmp_path, analysis_meta, change):
    client = FFLogsV2Client("id", "secret", server_region="CN")
    _stub_report_download(monkeypatch, client, analysis_meta)
    for code, selection in (("OLD", SELECTION), ("NEW", {**SELECTION, **change})):
        analysis_meta.report["friendlies"][0]["type"] = selection["spec_name"]
        analysis_meta.report["fights"][0]["boss"] = selection["encounter_id"]
        result = batch._stratified_batch_download(
            client, [_record(code, 95)], {"90-100": 1}, tmp_path, selection=selection,
        )
        assert result["existing"] == 0 and result["success"] == 1


def test_player_details_cannot_select_another_job(monkeypatch, tmp_path, analysis_meta):
    client = FFLogsV2Client("id", "secret", server_region="CN")
    _stub_report_download(monkeypatch, client, analysis_meta)
    actor = analysis_meta.report["friendlies"][0]
    actor["name"] = "Other"
    analysis_meta.report["friendlies"].append({**actor, "id": 4, "name": "Player", "type": "Machinist"})
    monkeypatch.setattr(client, "_get_fight_players", lambda *_: [{"id": 4, "name": "Player"}])
    result = batch._stratified_batch_download(
        client, [_record("MISMATCH", 95)], {"90-100": 1}, tmp_path, selection=SELECTION,
    )
    assert result["failed"] == 1 and not list(tmp_path.rglob("*.json.br"))


@pytest.mark.parametrize("first, second", [("events-only", "damage-only"), ("damage-only", "default")])
def test_batch_preserves_existing_contents_when_switching_modes(monkeypatch, tmp_path, analysis_meta, first, second):
    client = FFLogsV2Client("id", "secret", server_region="CN")
    _stub_report_download(monkeypatch, client, analysis_meta)
    records = [_record("SAME", 95)]
    for mode in (first, second, first):
        result = batch._stratified_batch_download(client, records, {"90-100": 1}, tmp_path, mode, selection=SELECTION)
    assert result["existing"] == 1
    payload = read_json_br(next(tmp_path.rglob("*.json.br")))
    assert payload["events_complete"] and payload["damage_table"] == {"entries": []}


def test_batch_reuses_complete_local_report_after_ranking_changes(monkeypatch, tmp_path, analysis_meta):
    client = FFLogsV2Client("id", "secret", server_region="CN")
    _stub_report_download(monkeypatch, client, analysis_meta)
    record = _record("ABC123", 95)
    batch._stratified_batch_download(client, [record], {"90-100": 1}, tmp_path, selection=SELECTION)
    path = next(tmp_path.rglob("*.json.br"))
    before = read_json_br(path)

    def unexpected_metadata(*_args):
        pytest.fail("完整战斗不应重新下载")

    monkeypatch.setattr(client, "get_report_fights", unexpected_metadata)
    result = batch._stratified_batch_download(
        client, [replace(record, amount=456)], {"90-100": 1}, tmp_path,
        selection={**SELECTION, "metric": "dps"},
    )

    assert result["existing"] == 1 and result["success"] == 0
    assert read_json_br(path) == {
        **before, "player_dps": 456, "ranking": {**before["ranking"], "metric": "dps"},
    }


def test_batch_reuse_preserves_mtime_with_unchanged_ranking(monkeypatch, tmp_path, analysis_meta):
    client = FFLogsV2Client("id", "secret", server_region="CN")
    _stub_report_download(monkeypatch, client, analysis_meta)
    record = _record("ABC123", 95)
    batch._stratified_batch_download(client, [record], {"90-100": 1}, tmp_path, selection=SELECTION)
    path = next(tmp_path.rglob("*.json.br"))
    utime(path, (1, 1))
    mtime = path.stat().st_mtime_ns

    def unexpected_metadata(*_args):
        pytest.fail("完整战斗不应重新下载")

    monkeypatch.setattr(client, "get_report_fights", unexpected_metadata)
    with ThreadPoolExecutor(max_workers=1) as damage_pool:
        result = batch._download_report(
            client, record, path.parent, "default", {**SELECTION, "server_region": "CN"},
            damage_pool=damage_pool,
        )

    assert result == ("existing", path)
    assert path.stat().st_mtime_ns == mtime


def test_existing_valid_inventory_fills_quota_without_querying_reports(monkeypatch, tmp_path, analysis_meta):
    client = FFLogsV2Client("id", "secret", server_region="CN")
    _stub_report_download(monkeypatch, client, analysis_meta)
    record = _record("EXISTING", 95)
    first = batch._stratified_batch_download(
        client, [record], {"90-100": 1}, tmp_path, "events-only",
        selection=SELECTION,
    )
    assert first["success"] == 1

    class UnexpectedReports:
        def __iter__(self):
            pytest.fail("本地配额已满时不应请求历史候选")

    monkeypatch.setattr(client, "get_report_fights", lambda *args, **kwargs: pytest.fail("不应重新下载"))
    monkeypatch.setattr(batch, "read_json_br", lambda *_args: pytest.fail("索引命中不应解压旧报告"))
    second = batch._stratified_batch_download(
        client, UnexpectedReports(), {"90-100": 1}, tmp_path, "events-only",
        selection=SELECTION,
    )
    assert second["counts"] == {"90-100": 1}
    assert second["existing"] == 1 and second["success"] == 0


def test_percentile_drift_does_not_download_same_report_into_another_bucket(
    monkeypatch, tmp_path, analysis_meta,
):
    client = FFLogsV2Client("id", "secret", server_region="CN")
    _stub_report_download(monkeypatch, client, analysis_meta)
    first = batch._stratified_batch_download(
        client, [_record("SAME", 35)], {"30-40": 1}, tmp_path,
        "events-only",
        selection=SELECTION,
    )
    assert first["success"] == 1
    second = batch._stratified_batch_download(
        client, [_record("SAME", 45), _record("OTHER", 45)],
        {"30-40": 1, "40-50": 1}, tmp_path,
        "events-only",
        selection=SELECTION,
    )
    assert second["counts"] == {"30-40": 1, "40-50": 1}
    assert second["existing"] == 1 and second["success"] == 1
    assert [read_json_br(path)["report_code"] for path in (tmp_path / "40-50").glob("*.json.br")] == ["OTHER"]


def test_inventory_revalidates_changed_reports_and_only_fills_missing(monkeypatch, tmp_path, analysis_meta):
    client = FFLogsV2Client("id", "secret", server_region="CN")
    _stub_report_download(monkeypatch, client, analysis_meta)
    records = [_record(code, 95) for code in ("FIRST", "STALE", "LAST")]
    batch._stratified_batch_download(client, records, {"90-100": 3}, tmp_path, "events-only", selection=SELECTION)
    stale = tmp_path / "90-100" / batch._build_batch_output_filename("STALE", 33, "Player")
    payload = read_json_br(stale)
    payload["events_complete"] = False
    write_json_br(stale, payload)
    reads, requested = [], []
    original_read, original_metadata = batch.read_json_br, client.get_report_fights

    def read(path):
        reads.append(Path(path))
        return original_read(path)

    def metadata(code, **kwargs):
        requested.append(code)
        return original_metadata(code, **kwargs)

    monkeypatch.setattr(batch, "read_json_br", read)
    monkeypatch.setattr(client, "get_report_fights", metadata)
    result = batch._stratified_batch_download(
        client, [*records, _record("NEW", 95)], {"90-100": 4}, tmp_path, "events-only",
        selection=SELECTION,
    )
    assert result["existing"] == 2 and result["success"] == 2
    assert result["counts"] == {"90-100": 4}
    assert sorted(requested) == ["NEW", "STALE"]
    assert {path.name for path in reads} == {
        batch._build_batch_output_filename(code, 33, "Player") for code in ("STALE", "NEW")
    }


def test_validation_download_is_flat_and_rejects_wrong_report_region(monkeypatch, tmp_path, analysis_meta):
    client = FFLogsV2Client("id", "secret", server_region="NA")
    requested = []

    def metadata(code):
        requested.append(code)
        return replace(analysis_meta, code=code, region="CN" if code == "WRONG" else "NA")

    monkeypatch.setattr(client, "get_report_fights", metadata)
    monkeypatch.setattr(client, "get_fight_events", lambda *args, **kwargs: [])
    output = tmp_path / "raw/VAL/FRU"
    reports = [_record("LOW", 85), _record("WRONG", 95), _record("VALID", 97)]
    result = batch._stratified_batch_download(
        client, reports, {"90-100": 1}, output, "events-only",
        bucket_directories=False,
        selection=SELECTION,
    )

    assert result["counts"] == {"90-100": 1}
    assert result["success"] == 1 and result["failed"] == 1
    assert requested == ["WRONG", "VALID"]
    files = list(output.glob("*.json.br"))
    assert len(files) == 1
    assert not (output / "90-100").exists()
    payload = read_json_br(files[0])
    assert payload["ranking"]["server_region"] == "NA"
    assert payload["ranking"]["percentile_bucket"] == "90-100"
    assert payload["report_region"] == "NA"

    monkeypatch.setattr(client, "get_report_fights", lambda *args, **kwargs: pytest.fail("已有验证文件应复用"))
    repeated = batch._stratified_batch_download(
        client, [_record("VALID", 97)], {"90-100": 1}, output, "events-only",
        bucket_directories=False,
        selection=SELECTION,
    )
    assert repeated["existing"] == 1 and repeated["success"] == 0
