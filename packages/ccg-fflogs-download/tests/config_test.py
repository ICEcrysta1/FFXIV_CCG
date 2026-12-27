"""下载目标代号与 FFLogs 两级 ID 映射测试。"""

from decimal import Decimal
from pathlib import Path

import pytest
from ccg_config.yaml import write_yaml
from ccg_fflogs_download.config import (
    load_download_encounters,
    load_validation_ratio,
    resolve_download_encounter,
)


def test_all_configured_encounters_have_unique_ids_and_expected_zones():
    entries = load_download_encounters()
    assert len(entries) == 20
    assert resolve_download_encounter("fru").encounter_id == 1079
    assert resolve_download_encounter("65").alias == "FRU"
    assert [resolve_download_encounter(f"M{index}s").zone_id for index in range(1, 12)] == (
        [62] * 4 + [68] * 4 + [73] * 3
    )
    assert resolve_download_encounter("M12sI").encounter_id == 104
    assert resolve_download_encounter("M12sII").encounter_id == 105
    extremes = [resolve_download_encounter(f"ex{index}") for index in range(4, 9)]
    assert [(entry.alias, entry.zone_id, entry.encounter_id) for entry in extremes] == [
        ("EX4", 67, 1080),
        ("EX5", 67, 1081),
        ("EX6", 67, 1082),
        ("EX7", 72, 1083),
        ("EX8", 72, 1084),
    ]
    assert resolve_download_encounter("DancingMad").encounter_id == 1085
    assert resolve_download_encounter("DancingMad").zone_id == 76
    assert resolve_download_encounter("76").alias == "DancingMad"


def test_multi_encounter_zone_requires_alias():
    with pytest.raises(ValueError, match="M1s.*M4s"):
        resolve_download_encounter("62")


def test_invalid_or_duplicate_config_is_rejected(tmp_path: Path):
    path = tmp_path / "encounters.yaml"
    write_yaml(path, {
        "encounters": {
            "FRU": {"zone_id": 65, "encounter_id": 1079, "group": "ultimate"},
            "Other": {"zone_id": 68, "encounter_id": 1079, "group": "raid"},
        },
    })
    with pytest.raises(ValueError, match="duplicate"):
        load_download_encounters(path)


def test_default_validation_ratio():
    assert load_validation_ratio() == Decimal("0.10")


@pytest.mark.parametrize("value", [0, -0.1, 1.1, True, "0.2", None, float("nan")])
def test_invalid_validation_ratio_is_rejected(tmp_path, value):
    path = tmp_path / "batch.yaml"
    write_yaml(path, {"validation_ratio": value})
    with pytest.raises(ValueError, match="validation_ratio"):
        load_validation_ratio(path)


def test_configured_validation_ratio(tmp_path):
    path = tmp_path / "batch.yaml"
    write_yaml(path, {"validation_ratio": 0.07})
    assert load_validation_ratio(path) == Decimal("0.07")
