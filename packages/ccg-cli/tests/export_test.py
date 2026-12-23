"""ONNX 导出命令、回放和发布验收流程。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from ccg_cli import export as workflow
from ccg_cli import menu
from ccg_models_export.release.policy import minimum_empty_action_budget


def test_export_cli_accepts_no_arguments_and_uses_env_config(monkeypatch, tmp_path):
    checkpoint = tmp_path / "best.pt"
    output = tmp_path / "deployment"
    config = SimpleNamespace(
        checkpoint_path=checkpoint,
        output_dir=output,
        deployment_profile_path=None,
        opset=18,
        precision="bf16",
        ort_provider="CUDAExecutionProvider",
        validation_devices=("cuda",),
        overwrite=True,
    )
    received = []
    monkeypatch.setattr(workflow, "load_export_config", lambda **_kwargs: config)
    monkeypatch.setattr(
        workflow,
        "export_from_config",
        lambda value: received.append(value) or output,
    )

    assert menu.run_export(["graph"]) == 0
    assert received == [config]


@pytest.fixture
def config(monkeypatch, tmp_path):
    config = SimpleNamespace(
        checkpoint_path=tmp_path / "best.pt", output_dir=tmp_path / "deployment",
        precision="bf16", ort_provider="CUDAExecutionProvider", validation_devices=("cuda",),
    )
    monkeypatch.setattr(workflow, "load_export_config", lambda **_kwargs: config)
    monkeypatch.setattr(workflow, "export_from_config", lambda cfg: cfg.output_dir)
    return config


@pytest.fixture
def parity(monkeypatch, tmp_path):
    parity = SimpleNamespace(
        empty_max_steps=minimum_empty_action_budget(128), empty_max_gcds=128,
        empty_report_path=tmp_path / "empty.json", scene_max_steps=100,
        scene_report_path=tmp_path / "scene.json", tolerance=None,
    )
    monkeypatch.setattr(workflow, "load_parity_config", lambda: parity)
    return parity


def test_full_workflow_returns_gate_exit_without_raising(monkeypatch, capsys, config):
    monkeypatch.setattr(workflow, "print_release_status", lambda _config, **_kwargs: None)

    def fail_parity(export, scenarios):
        assert export is config
        assert scenarios == ("empty", "scene")
        raise AssertionError("; ".join(f"{scenario} mismatch" for scenario in scenarios))

    monkeypatch.setattr(workflow, "run_parities", fail_parity)
    assert workflow.run("all") == 2
    output = capsys.readouterr().out
    assert "部署包尚未通过完整发布验收" in output
    assert "empty mismatch" in output
    assert "scene mismatch" in output


def test_full_workflow_reports_scene_preflight_failures_without_release_report(
    monkeypatch, config, parity, capsys,
):
    prepared = []

    def fail_request(**kwargs):
        assert kwargs["checkpoint"] == config.checkpoint_path
        prepared.append(kwargs["scene_mode"])
        raise FileNotFoundError("autoregressive scene raw JSON not found")

    monkeypatch.setattr(workflow, "load_replay_config", fail_request)
    monkeypatch.setattr(
        workflow, "run_rollout_parities",
        lambda *_args, **_kwargs: pytest.fail("无有效场景请求时不应启动验收"),
    )
    assert workflow.run("all") == 2
    output = capsys.readouterr().out
    assert prepared == ["empty", "cache"]
    assert "empty: autoregressive scene raw JSON not found" in output
    assert "scene: autoregressive scene raw JSON not found" in output
    assert "发布状态校验失败" in output
    assert "完整流程通过" not in output
    assert not (config.output_dir / "release_report.json").exists()


@pytest.mark.parametrize("invalid_report", [False, True])
def test_full_workflow_handles_release_audit_result(monkeypatch, config, capsys, invalid_report):
    monkeypatch.setattr(workflow, "run_parities", lambda *_args: None)

    def verify(package, **kwargs):
        assert package == config.output_dir
        assert kwargs == {"require_validated": True, "audit_history": True}
        if invalid_report:
            raise ValueError("release parity evidence hash mismatch")
        return {"status": "release_validated", "requirements": {}, "runtime_targets": {}}

    monkeypatch.setattr(workflow, "verify_release", verify)
    assert workflow.run("all") == (2 if invalid_report else 0)
    output = capsys.readouterr().out
    assert ("完整流程通过" in output) is not invalid_report
    if invalid_report:
        assert "release parity evidence hash mismatch" in output


def test_workflow_cli_forwards_explicit_checkpoint(monkeypatch, tmp_path, config):
    checkpoint = tmp_path / "epoch_001.pt"
    received = []
    monkeypatch.setattr(workflow, "load_export_config", lambda **opts: received.append(opts) or config)
    monkeypatch.setattr(workflow, "_validate_release", lambda _config: 0)
    assert menu.main(["--action", "export", "--checkpoint", str(checkpoint)]) == 0
    assert menu.main(["--action", "export", "all", "--checkpoint", str(checkpoint)]) == 0
    assert received == [{"checkpoint": checkpoint}] * 2


def test_full_workflow_stops_after_export_failure(monkeypatch, capsys, config):
    def fail(_config):
        raise FileExistsError("deployment exists")

    monkeypatch.setattr(workflow, "export_from_config", fail)
    monkeypatch.setattr(workflow, "run_parities", lambda *_args: pytest.fail("失败后不得继续后续流程"))
    assert workflow.run("all") == 1
    assert "ONNX 导出失败，已停止发布流程：deployment exists" in capsys.readouterr().out


@pytest.mark.parametrize(("precision", "provider", "message"), [
    ("float16", "CPUExecutionProvider", "non-CPU"),
    ("bf16", "CUDAExecutionProvider", "validation-devices cuda"),
])
def test_export_env_checks_same_device_rules_as_graph(config, precision, provider, message):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    config.precision = precision
    config.ort_provider = provider
    config.validation_devices = ("cpu",)
    with pytest.raises(ValueError, match=message):
        workflow.run("env")


def test_formal_workflow_checks_scenario_budget(config, parity):
    parity.empty_max_steps -= 1
    with pytest.raises(AssertionError, match="action budget is too small"):
        workflow.run("empty-parity")
    parity.scene_max_steps = 99
    with pytest.raises(AssertionError, match="max_steps >= 100"):
        workflow.run("scene-parity")


@pytest.mark.parametrize("invalid_empty", [False, True])
def test_workflow_prepares_all_scenarios_and_submits_one_batch(monkeypatch, config, parity, invalid_empty):
    prepared, submitted = [], []

    def prepare(**kwargs):
        assert kwargs["checkpoint"] == config.checkpoint_path
        assert kwargs["policy_precision"] == config.precision
        mode = kwargs["scene_mode"]
        prepared.append(mode)
        if invalid_empty and mode == "empty":
            raise ValueError("invalid empty config")
        return mode

    def run(configs, **kwargs):
        submitted.append((configs, kwargs))
        return kwargs["output_paths"]

    monkeypatch.setattr(workflow, "load_replay_config", prepare)
    monkeypatch.setattr(workflow, "run_rollout_parities", run)
    if invalid_empty:
        with pytest.raises(AssertionError, match="invalid empty config"):
            workflow.run_parities(config, ("empty", "scene"))
    else:
        workflow.run_parities(config, ("empty", "scene"))
    assert prepared == ["empty", "cache"]
    assert len(submitted) == 1
    configs, kwargs = submitted[0]
    assert configs == (["cache"] if invalid_empty else ["empty", "cache"])
    assert kwargs == {
        "onnx_package_path": config.output_dir, "provider": config.ort_provider,
        "release_gate": True, "tolerance": parity.tolerance,
        "output_paths": [parity.scene_report_path] if invalid_empty else [parity.empty_report_path, parity.scene_report_path],
    }


def test_onnx_replay_workflow_uses_batch_entrypoint(monkeypatch, tmp_path):
    output = tmp_path / "rollout.md"
    config = SimpleNamespace(output_path=output)
    monkeypatch.setattr(workflow, "load_export_config", lambda **_kwargs: SimpleNamespace(output_dir=tmp_path, ort_provider="CPUExecutionProvider"))
    def load(**kwargs):
        assert kwargs["backend"] == "onnxruntime"
        return config
    monkeypatch.setattr(workflow, "load_replay_config", load)
    calls = []
    def run(configs):
        calls.append(configs)
        yield "result"
    monkeypatch.setattr(workflow, "run_replays", run)
    monkeypatch.setattr(workflow, "write_markdown", lambda result, path: path if result == "result" else pytest.fail("wrong result"))
    workflow.run("run")
    assert calls == [[config]]
