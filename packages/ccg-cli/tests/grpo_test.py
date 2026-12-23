"""统一入口的 GRPO 参数覆盖和 checkpoint 选择。"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace

import pytest
from ccg_cli import grpo, menu
from ccg_config.grpo import GrpoConfig
from ccg_config.policy import PolicyRunConfig
from ccg_tensorboard import server


@pytest.fixture
def grpo_cli(monkeypatch, tmp_path):
    config = PolicyRunConfig(raw_data_dir=tmp_path / "raw-default", output_dir=tmp_path / "bc", job_tag=None)
    calls = {}
    monkeypatch.setattr(server, "training_monitor", lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(grpo, "resolve_policy_model_config_path", lambda value: tmp_path / "config.yaml")
    monkeypatch.setattr(grpo, "load_grpo_run_config", lambda path: (config, GrpoConfig()))
    monkeypatch.setattr(grpo, "resolve_policy_model_identity", lambda path: ("black_mage", "artzip"))
    monkeypatch.setattr(grpo, "resolve_policy_device", lambda value: "cpu")
    monkeypatch.setattr(grpo, "resolve_policy_checkpoint_path", lambda output_dir: output_dir / "best.pt")

    def load_sources(config):
        calls["scene_config"] = config
        return [tmp_path / "scene.json"]

    def run_training(config, **kwargs):
        calls["config"] = config
        calls["kwargs"] = kwargs
        return {"final_checkpoint": tmp_path / "grpo" / "final.pt"}

    monkeypatch.setattr(grpo, "load_training_sources", load_sources)
    monkeypatch.setattr(grpo, "run_grpo_training", run_training)
    return config, calls


def test_grpo_cli_forwards_max_files_and_overrides(capsys, tmp_path, grpo_cli):
    input_config, calls = grpo_cli
    output_dir = tmp_path / "custom-output" / "grpo-run"
    assert menu.main([
        "--action", "grpo", "--config", str(tmp_path / "config.yaml"),
        "--max-files", "7", "--group-size", "5", "--iterations", "2",
        "--output-dir", str(output_dir), "--device", "cpu", "--lr", "0.01", "--warmup-steps", "0",
    ]) == 0

    assert calls["scene_config"].max_files == 7
    assert calls["config"].max_files == 7
    assert calls["config"].output_dir == output_dir
    assert calls["scene_config"].job_tag == "black_mage"
    assert calls["kwargs"]["grpo"].group_size == 5
    assert calls["kwargs"]["grpo"].max_iterations == 2
    assert calls["kwargs"]["grpo"].learning_rate == 0.01
    assert calls["kwargs"]["grpo"].warmup_steps == 0
    assert calls["kwargs"]["checkpoint_path"] == input_config.output_dir / "best.pt"
    assert calls["kwargs"]["output_dir"] == output_dir
    assert calls["kwargs"]["tensorboard_output_dir"] == input_config.output_dir
    assert calls["kwargs"]["device_name"] == "cpu"
    assert "final.pt" in capsys.readouterr().out


def test_grpo_cli_reuses_training_max_files_when_cli_is_absent(monkeypatch, capsys, tmp_path, grpo_cli):
    input_config, calls = grpo_cli
    monkeypatch.setattr(
        grpo, "load_grpo_run_config", lambda path: (replace(input_config, max_files=1280), GrpoConfig())
    )
    checkpoint = tmp_path / "iteration_002.pt"
    assert menu.main([
        "--action", "grpo", "--config", str(tmp_path / "config.yaml"),
        "--checkpoint", str(checkpoint), "--device", "cpu",
    ]) == 0

    assert calls["scene_config"].max_files == 1280
    assert calls["config"].max_files == 1280
    assert calls["kwargs"]["checkpoint_path"] == checkpoint
    assert "final.pt" in capsys.readouterr().out


def test_grpo_cli_rejects_non_positive_max_files(tmp_path, grpo_cli):
    with pytest.raises(ValueError, match="--max-files must be >= 1"):
        menu.run_grpo(["--config", str(tmp_path / "config.yaml"), "--max-files", "0"])
