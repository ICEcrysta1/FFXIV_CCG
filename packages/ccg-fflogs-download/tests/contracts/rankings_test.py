"""验证历史百分位的读取与分桶边界。"""

import pytest
from ccg_fflogs_download.contracts.rankings import _historical_report_from_rank
from ccg_runtime.data.layout import percentile_bucket


@pytest.mark.parametrize("value,bucket", [
    (0, "00-10"), (9.999, "00-10"), (10, "10-20"), (89.999, "80-90"),
    (90, "90-100"), (100, "90-100"),
])
def test_bucket_boundaries(value, bucket):
    assert percentile_bucket(value) == bucket


@pytest.mark.parametrize("value", [None, True, -0.1, 100.1, float("nan"), float("inf")])
def test_unknown_or_invalid_percentile_is_not_guessed(value):
    with pytest.raises((TypeError, ValueError)):
        percentile_bucket(value)


def test_parse_requires_historical_percentile_and_preserves_zero():
    rank = {
        "report": {"code": "ABC123", "fightID": 33}, "spec": "BlackMage",
        "historicalPercent": 0, "amount": 123, "lockedIn": True,
    }
    record = _historical_report_from_rank(rank, player_name="Player", lodestone_id=1, spec_name="BlackMage")
    assert record.percentile == 0
    assert record.bucket == "00-10"
    assert record.ranking_metadata()["timeframe"] == "historical"
    del rank["historicalPercent"]
    rank["rankPercent"] = 90
    assert _historical_report_from_rank(rank, player_name="Player", lodestone_id=1, spec_name="BlackMage") is None
