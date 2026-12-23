"""GRPO 默认值、策略清单和共享训练设置校验。"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from ccg_config.grpo import GrpoConfig, load_grpo_run_config


def test_grpo_config_rejects_nonpositive_time_horizon():
    with pytest.raises(ValueError, match="max_duration_seconds must be > 0"):
        GrpoConfig(max_duration_seconds=0.0)


def test_load_grpo_run_config_reads_shared_training_max_files(tmp_path):
    """GRPO 与 BC 共用模型 YAML 的 training.max_files，校验规则也一致。"""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "raw_data_dir": "raw",
                "output_dir": "artifacts/checkpoints/run",
                "training": {"max_files": 1280},
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    run_config, _ = load_grpo_run_config(config_path)
    assert run_config.max_files == 1280

    config_path.write_text(
        yaml.safe_dump({"training": {"max_files": 0}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="max_files must be >= 1 or null"):
        load_grpo_run_config(config_path)

    config_path.write_text(
        yaml.safe_dump({"training": {"max_files": "1280"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="max_files must be a positive integer or null"):
        load_grpo_run_config(config_path)

    config_path.write_text(
        yaml.safe_dump({"training": {"compiled_cache_workers": 4}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="CONVERT_FFLOGS_WORKERS"):
        load_grpo_run_config(config_path)


def test_grpo_defaults_use_sixteen_samples_and_scene_time_horizon():
    config = GrpoConfig()
    assert config.group_size == 16
    assert config.max_duration_seconds is None


def test_grpo_artzip_sampling_settings():
    assert GrpoConfig().temperature == pytest.approx(1.3)
    _, config = load_grpo_run_config(Path("config/models/black_mage/artzip/config.yaml"))
    assert config.group_size == 16
    assert config.max_duration_seconds == pytest.approx(1200.0)
    assert config.temperature == pytest.approx(1.3)


def test_rejects_nested_grpo_config(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("training:\n  grpo:\n    group_size: 4\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"training\.grpo"):
        load_grpo_run_config(path)
