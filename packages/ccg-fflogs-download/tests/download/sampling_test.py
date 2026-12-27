"""验证历史记录筛选、角色去重和百分位配额。"""

from contextlib import closing
from threading import Barrier, Event
from types import SimpleNamespace

import pytest
from ccg_fflogs_download.download.sampling import (
    _allocate_percentile_quotas,
    _iter_historical_reports,
)


def test_200_reports_are_evenly_allocated_to_ten_buckets():
    quotas = _allocate_percentile_quotas(200)
    assert list(quotas) == [f"{lower:02d}-{lower + 10}" for lower in range(90, -1, -10)]
    assert list(quotas.values()) == [20] * 10


@pytest.mark.parametrize("total", [1, 9, 10, 203])
def test_remainders_preserve_total_and_differ_by_at_most_one(total):
    quotas = _allocate_percentile_quotas(total)
    assert sum(quotas.values()) == total
    assert max(quotas.values()) - min(quotas.values()) <= 1
    assert list(quotas.values()) == sorted(quotas.values(), reverse=True)


@pytest.mark.parametrize("value,error_type", [(0, ValueError), (-1, ValueError), (True, TypeError), (1.5, ValueError)])
def test_invalid_total_is_rejected(value, error_type):
    with pytest.raises(error_type):
        _allocate_percentile_quotas(value)


def _rank(code, percentile, **extra):
    return {
        "report": {"code": code, "fightID": 33}, "spec": "BlackMage",
        "historicalPercent": percentile, "amount": 123, "lockedIn": True, **extra,
    }


@pytest.mark.parametrize("partition", [None, 25])
def test_history_uses_non_best_records_and_excludes_anonymous_hidden_and_duplicates(partition):
    calls = []
    history_calls = []
    entries = [
        {"name": "Anonymous", "lodestoneID": 1},
        {"name": "Missing ID"},
        {"name": "Hidden", "lodestoneID": 2},
        {"name": "Player", "lodestoneID": 3},
        {"name": "Player", "lodestoneID": 3},
    ]
    def rankings(encounter, **kwargs):
        calls.append(kwargs)
        return {"rankings": entries, "hasMorePages": False}
    def history(lodestone, encounter, **kwargs):
        history_calls.append((lodestone, kwargs))
        return {
            "name": "Hidden" if lodestone == 2 else "Player", "hidden": lodestone == 2,
            "encounterRankings": {"ranks": [
                _rank("BEST", 100), _rank("LOW", 5), _rank("LOW", 5),
                _rank("OTHERJOB", 20, spec="WhiteMage"),
                _rank("PRIVATE", 30, hidden=True),
            ]},
        }
    client = SimpleNamespace(_cancelled=False, server_region="CN",
                             get_encounter_rankings=rankings, get_character_history=history)
    records = list(_iter_historical_reports(
        client, 1079, spec_name="BlackMage", metric="rdps", partition=partition,
    ))
    assert [(record.code, record.percentile) for record in records] == [("BEST", 100), ("LOW", 5)]
    assert sorted(item[0] for item in history_calls) == [2, 3]
    assert all(item[1]["partition"] == partition for item in history_calls)
    assert [call["partition"] for call in calls] == [partition]
    assert all("server_region" not in call for call in calls)
    assert all(call["page"] == 1 for call in calls)


def test_history_prefetch_is_bounded_and_emits_in_ranking_order():
    started = Barrier(10, timeout=5)
    second_finished = Event()
    history_calls = []

    def history(lodestone_id, *args, **kwargs):
        history_calls.append(lodestone_id)
        started.wait()
        if lodestone_id == 1:
            assert second_finished.wait(5)
        if lodestone_id == 2:
            second_finished.set()
        return {"id": lodestone_id, "encounterRankings": {"ranks": [_rank(f"R{lodestone_id}", 95)]}}

    client = SimpleNamespace(
        _cancelled=False, get_character_history=history,
        get_encounter_rankings=lambda *args, **kwargs: {
            "rankings": [{"name": f"Player {index}", "lodestoneID": index} for index in range(1, 21)],
            "hasMorePages": False,
        },
    )

    with closing(_iter_historical_reports(client, 1079, spec_name="BlackMage", metric="rdps")) as reports:
        assert next(reports).code == "R1"
    assert sorted(history_calls) == list(range(1, 11))


def test_history_discovery_honors_explicit_pagination_and_page_limit():
    calls = []
    def rankings(encounter, **kwargs):
        calls.append(kwargs["page"])
        return {"rankings": [{"name": "Player", "lodestoneID": kwargs["page"]}], "hasMorePages": True}
    client = SimpleNamespace(
        _cancelled=False, get_encounter_rankings=rankings,
        get_character_history=lambda *args, **kwargs: {"encounterRankings": {"ranks": []}},
    )
    assert list(_iter_historical_reports(client, 1079, spec_name="BlackMage", metric="rdps", partition=1, max_pages=2)) == []
    assert calls == [1, 2]


def test_character_histories_are_diversified_before_same_bucket_fallback():
    histories = {
        1: [_rank("AHIGH1", 95), _rank("AHIGH2", 96),
            _rank("AMID1", 55), _rank("AMID2", 52)],
        2: [_rank("BHIGH", 97), _rank("BMID", 58)],
    }

    def rankings(*args, **kwargs):
        return {"rankings": [
            {"name": "Player A", "lodestoneID": 1},
            {"name": "Player B", "lodestoneID": 2},
        ], "hasMorePages": False}

    def history(lodestone_id, *args, **kwargs):
        return {"id": lodestone_id, "name": f"Player {lodestone_id}",
                "encounterRankings": {"ranks": histories[lodestone_id]}}

    client = SimpleNamespace(
        _cancelled=False, get_encounter_rankings=rankings,
        get_character_history=history,
    )
    records = list(_iter_historical_reports(
        client, 1079, spec_name="BlackMage", metric="rdps",
    ))
    assert [record.code for record in records] == [
        "AHIGH1", "AMID1", "BHIGH", "BMID", "AHIGH2", "AMID2",
    ]
    assert [record.lodestone_id for record in records[:4]] == [1, 1, 2, 2]


def test_single_character_can_fill_quota_after_other_characters_are_exhausted():
    client = SimpleNamespace(
        _cancelled=False,
        get_encounter_rankings=lambda *args, **kwargs: {
            "rankings": [{"name": "Player", "lodestoneID": 1}],
            "hasMorePages": False,
        },
        get_character_history=lambda *args, **kwargs: {
            "id": 1, "name": "Player",
            "encounterRankings": {"ranks": [_rank("FIRST", 95), _rank("SECOND", 96)]},
        },
    )
    assert [record.code for record in _iter_historical_reports(
        client, 1079, spec_name="BlackMage", metric="rdps",
    )] == ["FIRST", "SECOND"]


def test_cancelled_discovery_does_not_query_api():
    client = SimpleNamespace(_cancelled=True)
    assert list(_iter_historical_reports(client, 1079, spec_name="BlackMage", metric="rdps", partition=1)) == []


def test_ranking_api_failure_is_not_reported_as_empty_candidate_pool():
    def fail(*args, **kwargs):
        raise RuntimeError("Invalid region specified.")

    client = SimpleNamespace(_cancelled=False, server_region="NA", get_encounter_rankings=fail)
    with pytest.raises(RuntimeError, match="地区 NA.*Invalid region specified"):
        list(_iter_historical_reports(
            client, 1079, spec_name="BlackMage", metric="rdps",
        ))


def test_unlinked_public_character_is_preserved_but_anonymous_report_is_excluded():
    calls = []
    histories = []
    def resolve(code, name, server_id):
        calls.append((code, name, server_id))
        return 1234 if code == "SEED" else None
    def history(lodestone_id, encounter_id, **kwargs):
        histories.append((lodestone_id, kwargs))
        return {"id": 1234, "name": "Public", "hidden": False, "encounterRankings": {"ranks": [_rank("CLEAR", 5)]}}
    client = SimpleNamespace(
        _cancelled=False, resolve_ranking_character_id=resolve, get_character_history=history,
        get_encounter_rankings=lambda *args, **kwargs: {"hasMorePages": False, "rankings": [
            {"name": "Public", "lodestoneID": 0, "server": {"id": 81}, "report": {"code": "MISSING"}},
            {"name": "Public", "lodestoneID": 0, "server": {"id": 81}, "report": {"code": "SEED"}},
            {"name": "Masked", "lodestoneID": 0, "server": {"id": 81}, "report": {"code": "a:DfrP27RKwgqBkQGA"}},
        ]},
    )
    records = list(_iter_historical_reports(client, 1079, spec_name="BlackMage", metric="rdps", partition=29))
    assert [record.code for record in records] == ["CLEAR"]
    assert records[0].character_id == 1234
    assert records[0].lodestone_id == 0
    assert calls == [("MISSING", "Public", 81), ("SEED", "Public", 81)]
    assert histories[0][0] is None
    assert histories[0][1]["character_id"] == 1234
