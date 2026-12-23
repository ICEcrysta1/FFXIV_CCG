"""校验源文件排名与百分位目录。"""

import pytest
from ccg_fflogs_convert.source.ranking import source_ranking


def test_source_ranking_checks_directory_and_preserves_unknown_percentile(tmp_path):
    source = tmp_path / "annotated" / "FRU" / "00-10" / "fight.json"
    assert source_ranking(source, None) == {
        "percentile": None, "percentile_bucket": "00-10",
    }
    with pytest.raises(ValueError, match="directory disagree"):
        source_ranking(source, {"percentile": 95.0, "percentile_bucket": "90-100"})
