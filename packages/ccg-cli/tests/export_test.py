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


def test_full_workflow_returns_gate_exit_without_raising(monkeypatch, capsys):
    monkeypatch.setattr(workflow, "check_environment", lambda **_kwargs: None)
    monkeypatch.setattr(workflow, "run_export", lambda **_kwargs: None)
    monkeypatch.setattr(workflow, "print_release_status", lambda **_kwargs: None)

    def fail_parity(scenarios, **_kwargs):
        assert scenarios == ("empty", "scene")
        raise AssertionError("; ".join(f"{scenario} mismatch" for scenario in scenarios))

    monkeypatch.setattr(workflow, "run_parities", fail_parity)

    assert workflow._run_all() == 2
    output = capsys.readouterr().out
    assert "部署包尚未通过完整发布验收" in output
    assert "empty mismatch" in output
    assert "scene mismatch" in output


def test_full_workflow_reports_scene_preflight_failures_without_release_report(
    monkeypatch, tmp_path, capsys,
):
    checkpoint = tmp_path / "best.pt"
    package = tmp_path / "deployment"
    package.mkdir()
    scene = tmp_path / "missing.json.br"
    prepared = []
    monkeypatch.setattr(workflow, "check_environment", lambda **_kwargs: None)
    monkeypatch.setattr(workflow, "run_export", lambda **_kwargs: None)
    monkeypatch.setattr(workflow, "load_export_config", lambda **_kwargs: SimpleNamespace(output_dir=package))
    monkeypatch.setattr(workflow.DeploymentManifest, "load", lambda *_args, **_kwargs: object())

    def fail_request(scenario, **kwargs):
        assert kwargs["checkpoint"] == checkpoint
        prepared.append(scenario)
        raise FileNotFoundError(f"autoregressive scene raw JSON not found: {scene}")

    monkeypatch.setattr(workflow, "_parity_request", fail_request)
    monkeypatch.setattr(
        workflow, "run_rollout_parities",
        lambda *_args, **_kwargs: pytest.fail("无有效场景请求时不应启动验收"),
    )

    assert workflow._run_all(checkpoint=checkpoint) == 2
    output = capsys.readouterr().out
    assert prepared == ["empty", "scene"]
    assert "empty: autoregressive scene raw JSON not found" in output
    assert "scene: autoregressive scene raw JSON not found" in output
    assert "deployment release report missing" in output
    assert "完整流程通过" not in output
    assert "部署包状态为 parity_failed" not in output
    assert not (package / "release_report.json").exists()


@pytest.mark.parametrize("invalid_report", [False, True])
def test_full_workflow_handles_release_audit_result(monkeypatch, tmp_path, capsys, invalid_report):
    monkeypatch.setattr(workflow, "check_environment", lambda **_kwargs: None)
    monkeypatch.setattr(workflow, "run_export", lambda **_kwargs: None)
    monkeypatch.setattr(workflow, "run_parities", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(workflow, "load_export_config", lambda **_kwargs: SimpleNamespace(output_dir=tmp_path))

    def verify(package, **kwargs):
        assert package == tmp_path
        assert kwargs == {"require_validated": False, "audit_history": True}
        if invalid_report:
            raise ValueError("release parity evidence hash mismatch")
        return {"status": "release_validated", "requirements": {}, "runtime_targets": {}}

    monkeypatch.setattr(workflow, "verify_release", verify)

    assert workflow._run_all() == (2 if invalid_report else 0)
    output = capsys.readouterr().out
    assert ("完整流程通过" in output) is not invalid_report
    if invalid_report:
        assert "release parity evidence hash mismatch" in output


def test_workflow_cli_forwards_explicit_checkpoint(monkeypatch, tmp_path):
    checkpoint = tmp_path / "epoch_001.pt"
    received = []

    def run_all(*, checkpoint):
        received.append(checkpoint)
        return 0

    monkeypatch.setattr(menu, "configured_checkpoint", lambda path: {"path": str(tmp_path / path)})
    monkeypatch.setattr(workflow, "_run_all", run_all)

    assert menu.main(["--action", "export", "--checkpoint", checkpoint.name]) == 0
    assert menu.main(["--action", "export", "all", "--checkpoint", checkpoint.name]) == 0
    assert received == [checkpoint, checkpoint]


@pytest.mark.parametrize(("stage", "error", "message", "blocked_stage"), [
    ("run_export", FileExistsError("deployment exists"), "ONNX 导出失败", "run_parities"),
    ("check_environment", RuntimeError("CUDA unavailable"), "ONNX 环境检查失败", "run_export"),
])
def test_full_workflow_reports_failure_and_stops_following_stages(
    monkeypatch, capsys, stage, error, message, blocked_stage,
):
    def fail(**_kwargs):
        raise error

    monkeypatch.setattr(workflow, "check_environment", lambda **_kwargs: None)
    monkeypatch.setattr(workflow, stage, fail)
    monkeypatch.setattr(
        workflow,
        blocked_stage,
        lambda *_args, **_kwargs: pytest.fail("失败后不得继续后续流程"),
    )

    assert workflow._run_all() == 1
    assert f"{message}，已停止发布流程：{error}" in capsys.readouterr().out


def test_formal_workflow_uses_fixed_precision_tolerance(monkeypatch, tmp_path):
    export_config = SimpleNamespace(
        checkpoint_path=tmp_path / "best.pt",
        output_dir=tmp_path / "deployment",
        precision="bf16",
        ort_provider="CUDAExecutionProvider",
    )
    parity_config = SimpleNamespace(
        empty_max_steps=minimum_empty_action_budget(128),
        empty_max_gcds=128,
        empty_report_path=tmp_path / "empty.json",
        scene_max_steps=100,
        scene_report_path=tmp_path / "scene.json",
        tolerance=None,
    )
    replay_config = SimpleNamespace()
    received = {}
    monkeypatch.setattr(workflow, "load_export_config", lambda **_kwargs: export_config)
    monkeypatch.setattr(workflow, "load_parity_config", lambda: parity_config)
    monkeypatch.setattr(
        workflow.DeploymentManifest,
        "load",
        lambda *_args, **_kwargs: SimpleNamespace(
            contract=SimpleNamespace(precision="bf16")
        ),
    )
    monkeypatch.setattr(
        workflow,
        "load_replay_config",
        lambda **_kwargs: replay_config,
    )

    def run_parity(configs, **kwargs):
        assert configs == (replay_config,)
        received.update(kwargs)
        return [tmp_path / "empty.json"]

    monkeypatch.setattr(workflow, "run_rollout_parities", run_parity)

    workflow.run_parities(("empty",))

    assert received["tolerance"] == pytest.approx(0.25)
    assert received["release_gate"] is True

    parity_config.empty_max_steps = minimum_empty_action_budget(128) - 1
    with pytest.raises(AssertionError, match="action budget is too small"):
        workflow.run_parities(("empty",))
    parity_config.empty_max_steps = minimum_empty_action_budget(128)

    parity_config.tolerance = 1.0
    with pytest.raises(AssertionError, match="fixed by manifest precision"):
        workflow.run_parities(("empty",))

    parity_config.tolerance = None
    export_config.precision = "float32"
    with pytest.raises(AssertionError, match="differs from the existing deployment package"):
        workflow.run_parities(("empty",))

    export_config.precision = "bf16"
    parity_config.scene_max_steps = 99
    with pytest.raises(AssertionError, match="max_steps >= 100"):
        workflow.run_parities(("scene",))


@pytest.mark.parametrize("invalid_empty", [False, True])
def test_workflow_prepares_all_scenarios_and_submits_one_batch(monkeypatch, tmp_path, invalid_empty):
    prepared, submitted = [], []
    checkpoint = tmp_path / "model.pt"
    settings = {
        "onnx_package_path": tmp_path / "deployment",
        "provider": "CPUExecutionProvider",
        "release_gate": True,
    }

    def prepare(scenario, **kwargs):
        assert kwargs["checkpoint"] == checkpoint
        prepared.append(scenario)
        if invalid_empty and scenario == "empty":
            raise ValueError("invalid empty config")
        return scenario, dict(settings, output_path=tmp_path / f"{scenario}.json")
    def run(configs, **kwargs):
        submitted.append((configs, kwargs))
        return kwargs["output_paths"]
    monkeypatch.setattr(workflow, "_parity_request", prepare)
    monkeypatch.setattr(workflow, "run_rollout_parities", run)
    if invalid_empty:
        with pytest.raises(AssertionError, match="invalid empty config"):
            workflow.run_parities(("empty", "scene"), checkpoint=checkpoint)
    else:
        workflow.run_parities(("empty", "scene"), checkpoint=checkpoint)
    assert prepared == ["empty", "scene"]
    assert len(submitted) == 1
    configs, kwargs = submitted[0]
    assert configs == (("scene",) if invalid_empty else ("empty", "scene"))
    assert kwargs == dict(settings, output_paths=[tmp_path / f"{scene}.json" for scene in configs])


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
    workflow.run_onnx_replay()
    assert calls == [[config]]
