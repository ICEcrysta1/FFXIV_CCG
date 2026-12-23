"""训练 CLI 启动方式测试。"""

from __future__ import annotations

import logging
import subprocess
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from ccg_cli import menu
from ccg_cli import training as train_cli
from ccg_config.training import PpgConfig, RunConfig
from ccg_tensorboard import server


@pytest.fixture(autouse=True)
def disable_monitor(monkeypatch):
    monkeypatch.setattr(server, "training_monitor", lambda *_args, **_kwargs: nullcontext())


@pytest.mark.parametrize("action", ["train", "resume"])
def test_train_help_uses_shared_launcher(action):
    launcher = Path(__file__).resolve().parents[3] / "ffxiv_ccg.sh"
    result = subprocess.run([str(launcher), "--action", action, "--help"], capture_output=True, text=True, check=True)
    assert "训练职业行为克隆模型" in result.stdout
    assert "--max-files" in result.stdout
    if action == "resume":
        assert "--checkpoint" in result.stdout


def test_train_main_forwards_cli_overrides(monkeypatch, caplog, tmp_path):
    """CLI 参数应覆盖职业配置，并先调用脚本层准备 cache。"""

    config_path = tmp_path / "job.yaml"
    raw_data_dir = tmp_path / "raw"
    output_dir = tmp_path / "checkpoints"
    loaded_config = RunConfig(
        raw_data_dir=Path("configured-data"),
        output_dir=Path("configured-checkpoints"),
        job_tag=None,
        max_files=5,
    )
    calls: dict[str, object] = {}

    def resolve_config(value):
        calls["config_arg"] = value
        return config_path

    def load_config(path):
        calls["loaded_config_path"] = path
        return loaded_config

    def resolve_model_identity(path):
        calls["job_config_path"] = path
        return "black_mage", "artzip"

    def resolve_device(value):
        calls["device_arg"] = value
        return "cuda:0"

    def fake_run_training(config, **kwargs):
        calls["config"] = config
        calls["training_kwargs"] = kwargs
        return {
            "data_spec": SimpleNamespace(
                job_tag="black_mage",
                num_actions=28,
                base_state_dim=149, state_dim=(149) + 2 * (28),
                scene_dim=7,
                skill_feature_dim=23,
            ),
            "output_dir": output_dir,
        }

    prepared_paths = [raw_data_dir / "prepared.json"]

    def fake_load_training_sources(config):
        calls["prepare_config"] = config
        calls["prepare_max_files"] = config.max_files
        return prepared_paths

    monkeypatch.setattr(train_cli, "resolve_policy_model_config_path", resolve_config)
    monkeypatch.setattr(train_cli, "load_run_config", load_config)
    monkeypatch.setattr(train_cli, "resolve_policy_model_identity", resolve_model_identity)
    monkeypatch.setattr(train_cli, "resolve_policy_device", resolve_device)
    monkeypatch.setattr(train_cli, "run_training", fake_run_training)
    monkeypatch.setattr(train_cli, "load_training_sources", fake_load_training_sources)
    monkeypatch.setattr(train_cli, "load_validation_sources", lambda _config: [Path("val.json.br")])
    monkeypatch.setattr(menu, "configured_checkpoint", lambda path, **_kwargs: path)
    argv = [
        "--action", "resume",
        "--config", str(config_path),
        "--raw-data-dir", str(raw_data_dir),
        "--output-dir", str(output_dir),
        "--epochs", "3",
        "--batch-size", "64",
        "--lr", "0.0005",
        "--max-files", "7",
        "--device", "cuda",
        "--checkpoint", str(tmp_path / "epoch_009.pt"),
        "--force-resume-data-mismatch",
    ]

    with caplog.at_level(logging.INFO):
        assert menu.main(argv) == 0

    assert calls["config_arg"] == config_path
    assert calls["loaded_config_path"] == config_path
    assert calls["job_config_path"] == config_path
    assert calls["device_arg"] == "cuda"
    assert calls["config"].job_tag == "black_mage"
    assert calls["config"].raw_data_dir == raw_data_dir
    assert calls["prepare_config"].raw_data_dir == raw_data_dir
    assert calls["prepare_max_files"] == 7
    assert calls["config"].max_files == 7
    assert calls["training_kwargs"] == {
        "raw_paths": prepared_paths,
        "validation_paths": [Path("val.json.br")],
        "output_dir": output_dir,
        "max_epochs": 3,
        "batch_size": 64,
        "learning_rate": 0.0005,
        "device_name": "cuda:0",
        "resume_path": tmp_path / "epoch_009.pt",
        "force_resume_data_mismatch": True,
    }
    assert any(
        record.name == "ccg_cli.training"
        and record.getMessage() == "输入 JSON 数量上限: 7（来源: --max-files）"
        for record in caplog.records
    )
    assert any(
        record.name == "ccg_cli.training"
        and "训练完成: job=black_mage model_variant=artzip" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.parametrize("ppg_enabled", [False, True])
def test_train_main_uses_config_and_environment_defaults(monkeypatch, ppg_enabled):
    """未提供 CLI 覆盖时，应把 None 和解析出的默认设备交给训练层。"""

    config_path = Path("config/models/machinist/artzip/config.yaml")
    loaded_config = RunConfig(
        raw_data_dir=Path("configured-data"),
        output_dir=Path("configured-checkpoints"),
        job_tag=None,
        ppg=PpgConfig(enabled=ppg_enabled),
    )
    calls: dict[str, object] = {}

    def resolve_config(value):
        calls["config_arg"] = value
        return config_path

    def resolve_model_identity(path):
        calls["job_config_path"] = path
        return "machinist", "artzip"

    def resolve_device(value):
        calls["device_arg"] = value
        return "cuda"

    monkeypatch.setattr(train_cli, "resolve_policy_model_config_path", resolve_config)
    monkeypatch.setattr(train_cli, "load_run_config", lambda path: loaded_config)
    monkeypatch.setattr(train_cli, "resolve_policy_model_identity", resolve_model_identity)
    monkeypatch.setattr(train_cli, "resolve_policy_device", resolve_device)

    def fake_run_training(config, **kwargs):
        calls["config"] = config
        calls["training_kwargs"] = kwargs
        return {
            "data_spec": SimpleNamespace(
                job_tag="machinist",
                num_actions=16,
                base_state_dim=100, state_dim=(100) + 2 * (16),
                scene_dim=4,
                skill_feature_dim=23,
            ),
            "output_dir": Path("output"),
        }

    monkeypatch.setattr(
        train_cli,
        "load_training_sources",
        lambda config: [Path("prepared.json")],
    )
    monkeypatch.setattr(train_cli, "run_training", fake_run_training)
    monkeypatch.setattr(train_cli, "load_validation_sources", lambda _config: [Path("val.json.br")])
    assert menu.main(["--action", "train"]) == 0

    assert calls["config_arg"] is None
    assert calls["job_config_path"] == config_path
    assert calls["device_arg"] is None
    assert calls["config"].job_tag == "machinist"
    assert calls["config"].ppg.enabled == ppg_enabled
    assert calls["training_kwargs"] == {
        "raw_paths": [Path("prepared.json")],
        "validation_paths": [Path("val.json.br")],
        "output_dir": None,
        "max_epochs": None,
        "batch_size": None,
        "learning_rate": None,
        "device_name": "cuda",
        "resume_path": None,
        "force_resume_data_mismatch": False,
    }


def test_train_main_uses_config_max_files_when_cli_is_absent(monkeypatch, tmp_path):
    """一键脚本不带参数时，数据量上限应来自 training.max_files。"""

    config_path = tmp_path / "job.yaml"
    loaded_config = RunConfig(
        raw_data_dir=Path("configured-data"),
        output_dir=Path("configured-checkpoints"),
        job_tag=None,
        max_files=5,
    )
    calls: dict[str, object] = {}

    def fake_run_training(config, **kwargs):
        calls["config"] = config
        calls["training_kwargs"] = kwargs
        return {
            "data_spec": SimpleNamespace(
                job_tag="black_mage",
                num_actions=28,
                base_state_dim=149, state_dim=(149) + 2 * (28),
                scene_dim=7,
                skill_feature_dim=23,
            ),
            "output_dir": Path("output"),
        }

    def fake_load_training_sources(config):
        calls["prepare_max_files"] = config.max_files
        return [Path("prepared.json")]

    monkeypatch.setattr(
        train_cli, "resolve_policy_model_config_path", lambda _value: config_path
    )
    monkeypatch.setattr(train_cli, "load_run_config", lambda _path: loaded_config)
    monkeypatch.setattr(
        train_cli, "resolve_policy_model_identity", lambda _path: ("black_mage", "artzip")
    )
    monkeypatch.setattr(train_cli, "resolve_policy_device", lambda _value: "cuda")
    monkeypatch.setattr(
        train_cli, "load_training_sources", fake_load_training_sources
    )
    monkeypatch.setattr(train_cli, "run_training", fake_run_training)
    monkeypatch.setattr(train_cli, "load_validation_sources", lambda _config: [Path("val.json.br")])
    assert menu.main(["--action", "train"]) == 0

    assert calls["prepare_max_files"] == 5
    assert calls["config"].max_files == 5
    assert calls["training_kwargs"]["raw_paths"] == [Path("prepared.json")]


def test_train_main_rejects_non_positive_cli_max_files(monkeypatch, tmp_path):
    """显式传入非法的 --max-files 时应在准备 cache 前直接失败。"""

    config_path = tmp_path / "job.yaml"
    loaded_config = RunConfig(
        raw_data_dir=Path("configured-data"),
        output_dir=Path("configured-checkpoints"),
        job_tag=None,
    )
    calls: dict[str, object] = {}

    monkeypatch.setattr(
        train_cli, "resolve_policy_model_config_path", lambda _value: config_path
    )
    monkeypatch.setattr(train_cli, "load_run_config", lambda _path: loaded_config)
    monkeypatch.setattr(
        train_cli, "resolve_policy_model_identity", lambda _path: ("black_mage", "artzip")
    )
    monkeypatch.setattr(
        train_cli,
        "load_training_sources",
        lambda config: calls.update(max_files=config.max_files) or [],
    )

    with pytest.raises(ValueError, match="--max-files must be >= 1"):
        menu.invoke_tool("train", action_args=["--max-files", "0"])

    assert calls == {}
