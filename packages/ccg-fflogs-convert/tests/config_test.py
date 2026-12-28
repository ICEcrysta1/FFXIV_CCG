"""FFLogs 转换配置加载测试。"""

import pytest
from ccg_config.yaml import read_yaml, write_yaml
from ccg_fflogs_convert.config import (
    load_convert_fflogs_config,
    load_convert_fflogs_job_config,
)
from ccg_fixtures.scene import DEFAULT_BASE_GCD


def test_convert_fflogs_config_loads_default_values():
    config = load_convert_fflogs_config()

    assert config.gcd_detection_defaults.fallback_seconds == pytest.approx(DEFAULT_BASE_GCD)
    assert config.gcd_detection_defaults.histogram_bin_width_ms == 10
    assert config.movement_detection.coordinate_scale == 100.0
    assert config.movement_detection.speed_threshold == pytest.approx(1 / 3)
    assert config.movement_detection.sample_step_seconds == 0.01
    assert config.movement_detection.merge_gap_gcds == 1.0
    assert config.movement_detection.minimum_window_gcds == 1.0


def test_convert_config_rejects_unknown_worker_field(tmp_path):
    path = tmp_path / "default.yaml"
    write_yaml(path, {"convert_fflogs": {"default_worker_count": 6}})
    with pytest.raises(ValueError, match="convert_fflogs options: default_worker_count"):
        load_convert_fflogs_config(path)


def test_convert_fflogs_job_config_loads_black_mage_probe_skill():
    job_config = load_convert_fflogs_job_config("black_mage")

    assert job_config.job_tag == "black_mage"
    assert job_config.gcd_detection.probe_skill_game_id == 3577
    assert job_config.gcd_detection.haste_excluded_buff_game_ids == (1000737,)
    assert job_config.gcd_detection.fallback_seconds == pytest.approx(DEFAULT_BASE_GCD)
    assert job_config.gcd_detection.probe_skill_cast_time_seconds == pytest.approx(2.0)
    assert job_config.movement_detection == load_convert_fflogs_config().movement_detection


def test_convert_fflogs_job_config_loads_machinist_probe_skill():
    job_config = load_convert_fflogs_job_config("machinist")

    assert job_config.job_tag == "machinist"
    assert job_config.gcd_detection.probe_skill_game_id == 7411
    assert job_config.gcd_detection.haste_excluded_buff_game_ids == ()
    assert job_config.gcd_detection.fallback_seconds == pytest.approx(DEFAULT_BASE_GCD)


@pytest.mark.parametrize("invalid_value", [0, -1.0])
def test_convert_fflogs_config_rejects_non_positive_probe_cast_time(tmp_path, invalid_value):
    from ccg_fflogs_convert.config import CONVERT_DEFAULT_CONFIG_PATH

    default_path = tmp_path / "default.yaml"
    write_yaml(default_path, read_yaml(CONVERT_DEFAULT_CONFIG_PATH))
    job_dir = tmp_path / "jobs"
    write_yaml(job_dir / "black_mage.yaml", {
        "job": {"key": "black_mage"},
        "gcd_detection": {"probe_skill_game_id": 3577, "probe_skill_cast_time_seconds": invalid_value},
    })

    with pytest.raises(ValueError, match="probe_skill_cast_time_seconds must be > 0"):
        load_convert_fflogs_job_config(
            "black_mage",
            default_path=default_path,
            job_dir=job_dir,
        )


@pytest.mark.parametrize("field", [
    "coordinate_scale", "speed_threshold", "sample_step_seconds",
    "merge_gap_gcds", "minimum_window_gcds",
])
@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_movement_detection_rejects_invalid_parameters(tmp_path, field, value):
    from ccg_fflogs_convert.config import CONVERT_DEFAULT_CONFIG_PATH

    payload = read_yaml(CONVERT_DEFAULT_CONFIG_PATH)
    payload["convert_fflogs"]["movement_detection"][field] = value
    path = tmp_path / "default.yaml"
    write_yaml(path, payload)
    with pytest.raises(ValueError, match=f"movement_detection.{field}"):
        load_convert_fflogs_config(path)


def test_movement_detection_rejects_removed_expansion_parameter(tmp_path):
    """无效的旧参数必须报错，禁止静默接受并污染缓存签名。"""
    from ccg_fflogs_convert.config import CONVERT_DEFAULT_CONFIG_PATH

    payload = read_yaml(CONVERT_DEFAULT_CONFIG_PATH)
    payload["convert_fflogs"]["movement_detection"]["maximum_expansion_per_side_seconds"] = 0.5
    path = tmp_path / "default.yaml"
    write_yaml(path, payload)
    with pytest.raises(ValueError, match="movement_detection options: maximum_expansion"):
        load_convert_fflogs_config(path)


def test_convert_fflogs_job_rejects_unknown_gcd_override(tmp_path):
    write_yaml(tmp_path / "black_mage.yaml", {
        "job": {"key": "black_mage"},
        "gcd_detection": {"probe_skill_game_id": 3577, "min_probe_cast": 5},
    })
    with pytest.raises(ValueError, match="gcd_detection options: min_probe_cast"):
        load_convert_fflogs_job_config("black_mage", job_dir=tmp_path)
