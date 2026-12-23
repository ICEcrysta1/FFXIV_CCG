"""回放命令行参数、场景分发与报告输出测试。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from ccg_cli import menu, replay
from ccg_models_replay.config import AutoregressiveReplayConfig
from ccg_models_replay.replay import ReplayResult


def test_cli_history_ablation(monkeypatch, tmp_path):
    calls = []
    config_kwargs = {}

    def fake_load_replay_config(**kwargs):
        config_kwargs.update(kwargs)
        return SimpleNamespace(output_path=tmp_path / "rollout.md")

    monkeypatch.setattr(
        replay,
        "load_replay_config",
        fake_load_replay_config,
    )
    monkeypatch.setattr(replay, "write_markdown", lambda result, path: calls.append((result, path)) or path)

    def fake_replays(configs, *, workers, history_limits):
        assert len(configs) == 1
        calls.append(("ablation", history_limits))
        yield (
            ReplayResult((), Path("checkpoint.pt"), Path("scene.pt"), "cpu"),
            ReplayResult((), Path("checkpoint.pt"), Path("scene.pt"), "cpu", history_limit=2),
            ReplayResult((), Path("checkpoint.pt"), Path("scene.pt"), "cpu", history_limit=4),
        )

    monkeypatch.setattr(replay, "run_replays", fake_replays)
    assert menu.main([
        "--action",
        "replay",
        "--history-ablation",
        "2",
        "4",
        "--temperature",
        "0.3",
        "--top-p",
        "0.85",
        "--backend",
        "onnxruntime",
        "--onnx-package",
        "deployment",
        "--ort-provider",
        "CPUExecutionProvider",
        "--no-use-kv-cache",
    ]) == 0
    assert ("ablation", (2, 4)) in calls
    assert config_kwargs["top_p"] == 0.85
    assert config_kwargs["backend"] == "onnxruntime"
    assert config_kwargs["onnx_package"] == Path("deployment")
    assert config_kwargs["ort_provider"] == "CPUExecutionProvider"
    assert config_kwargs["use_kv_cache"] is False


def test_parity_cli_uses_resolved_env_provider(monkeypatch, tmp_path):
    config = SimpleNamespace(
        output_path=tmp_path / "rollout.md",
        ort_provider="CPUExecutionProvider",
    )
    calls = {}
    monkeypatch.setattr(
        replay,
        "load_replay_config",
        lambda **_kwargs: config,
    )

    def fake_parity(_config, **kwargs):
        calls.update(kwargs)
        return kwargs["output_paths"]

    monkeypatch.setattr(replay, "run_rollout_parities", fake_parity)

    assert menu.main([
        "--action",
        "replay",
        "--parity-onnx-package",
        "deployment",
    ]) == 0

    assert calls["provider"] == "CPUExecutionProvider"


def test_parity_cli_forwards_precision_and_tolerance(monkeypatch, tmp_path):
    config = SimpleNamespace(
        output_path=tmp_path / "rollout.md",
        ort_provider="CUDAExecutionProvider",
    )
    config_kwargs = {}
    parity_kwargs = {}

    def fake_load_replay_config(**kwargs):
        config_kwargs.update(kwargs)
        return config

    def fake_parity(_config, **kwargs):
        parity_kwargs.update(kwargs)
        return kwargs["output_paths"]

    monkeypatch.setattr(replay, "load_replay_config", fake_load_replay_config)
    monkeypatch.setattr(replay, "run_rollout_parities", fake_parity)

    assert menu.main([
        "--action",
        "replay",
        "--backend",
        "pytorch",
        "--checkpoint",
        "selected.pt",
        "--precision",
        "float32",
        "--parity-onnx-package",
        "deployment",
        "--parity-tolerance",
        "0.0002",
    ]) == 0

    assert config_kwargs["checkpoint"] == Path("selected.pt")
    assert config_kwargs["policy_precision"] == "float32"
    assert parity_kwargs["tolerance"] == pytest.approx(2e-4)


@pytest.mark.parametrize("mode", ["parity", "history"])
def test_multi_scene_cli_uses_one_batch_and_distinct_reports(monkeypatch, tmp_path, mode):
    config = AutoregressiveReplayConfig(
        checkpoint_path=tmp_path / "model.pt",
        output_path=tmp_path / "rollout.md",
        scene_json_path=tmp_path / "scene.json.br",
        cache_dir=tmp_path / ".cache",
        model_context_capacity=17,
        cache_shard_size=512,
        cache_max_shards=2,
    )
    monkeypatch.setattr(replay, "load_replay_config", lambda **_kwargs: config)
    outputs = []
    calls = []
    def run(configs, **kwargs):
        calls.append((configs, kwargs))
        if mode == "parity":
            outputs.extend(kwargs["output_paths"])
            return kwargs["output_paths"]
        return [(SimpleNamespace(history_limit=4), SimpleNamespace(history_limit=0)) for _ in configs]
    monkeypatch.setattr(replay, "run_rollout_parities" if mode == "parity" else "run_replays", run)
    monkeypatch.setattr(replay, "write_markdown", lambda _result, path: outputs.append(path) or path)
    args = ["--scenes", str(config.scene_json_path), str(config.scene_json_path), "--workers", "2"]
    args += ["--parity-onnx-package", str(tmp_path / "deployment")] if mode == "parity" else ["--history-ablation", "0"]
    assert menu.main(["--action", "replay", *args]) == 0
    assert len(calls) == 1
    configs, kwargs = calls[0]
    assert len(configs) == 2 and kwargs["workers"] == 2
    assert len(outputs) == len(set(outputs)) == (2 if mode == "parity" else 4)
    if mode == "history":
        assert kwargs["history_limits"] == (0,)
