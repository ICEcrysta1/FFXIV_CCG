"""ONNX 根目录 `.env` 配置与 checkpoint 路径映射测试。"""

from __future__ import annotations

import pytest
from ccg_models_export.config import config as export_config_module
from ccg_models_export.config.config import (
    derive_onnx_output_dir,
    load_export_config,
    load_parity_config,
)
from ccg_models_export.release.policy import minimum_empty_action_budget


def test_checkpoint_outside_artifacts_requires_explicit_package(tmp_path):
    with pytest.raises(ValueError, match="or pass an explicit output directory"):
        derive_onnx_output_dir(tmp_path / "best.pt", project_root=tmp_path)


def test_export_config_reads_shared_and_export_env(monkeypatch, tmp_path):
    monkeypatch.setattr(export_config_module, "PROJECT_ROOT", tmp_path)
    checkpoint_dir = tmp_path / "artifacts" / "checkpoints" / "black_mage" / "artzip_bc"
    checkpoint_dir.mkdir(parents=True)
    checkpoint = checkpoint_dir / "best.pt"
    checkpoint.write_bytes(b"checkpoint")
    profile = tmp_path / "profile.json"
    monkeypatch.setattr(export_config_module, "resolve_policy_model_config_path", lambda: tmp_path / "model.yaml")
    monkeypatch.setenv("TRAINING_MODEL_CHECKPOINT", str(checkpoint))
    monkeypatch.setenv("AUTOREGRESSIVE_REPLAY_CHECKPOINT", str(tmp_path / "replay-only.pt"))
    monkeypatch.setenv("AUTOREGRESSIVE_REPLAY_ORT_PROVIDER", "CPUExecutionProvider")
    monkeypatch.setenv("ONNX_EXPORT_DEPLOYMENT_PROFILE", str(profile))
    monkeypatch.setenv("ONNX_EXPORT_OPSET", "19")
    monkeypatch.setenv("ONNX_EXPORT_PRECISION", "float32")
    monkeypatch.setenv("ONNX_EXPORT_VALIDATION_DEVICES", "cpu,cuda")
    monkeypatch.setenv("ONNX_EXPORT_OVERWRITE", "true")

    config = load_export_config()

    assert config.checkpoint_path == checkpoint.resolve()
    # 部署包目录已改为按 checkpoint 推导；旧 .env 的 ONNX_PACKAGE 不再参与。
    assert config.output_dir == derive_onnx_output_dir(checkpoint, project_root=tmp_path)
    assert config.deployment_profile_path == profile.resolve()
    assert config.opset == 19
    assert config.precision == "float32"
    assert config.ort_provider == "CPUExecutionProvider"
    assert config.validation_devices == ("cpu", "cuda")
    assert config.overwrite is True
    assert not hasattr(config, "history_capacity")


def test_export_config_ignores_legacy_onnx_package_env(monkeypatch, tmp_path):
    """AUTOREGRESSIVE_REPLAY_ONNX_PACKAGE 已不再读取，不能让旧值劫持部署包目录。"""
    monkeypatch.setattr(export_config_module, "PROJECT_ROOT", tmp_path)
    checkpoint_root = tmp_path / "artifacts" / "checkpoints" / "black_mage" / "artzip_bc"
    checkpoint_root.mkdir(parents=True)
    checkpoint = checkpoint_root / "best.pt"
    checkpoint.write_bytes(b"checkpoint")
    legacy_package = tmp_path / "artifacts" / "exports" / "black_mage" / "legacy_run"
    legacy_package.mkdir(parents=True)
    monkeypatch.setenv("AUTOREGRESSIVE_REPLAY_ONNX_PACKAGE", str(legacy_package))

    config = export_config_module.load_export_config(checkpoint=checkpoint)

    assert config.output_dir == (
        tmp_path / "artifacts" / "exports" / "black_mage" / "artzip_bc"
    ).resolve()
    assert config.output_dir != legacy_package.resolve()
    with pytest.raises(ValueError, match="deployment directory"):
        load_export_config(checkpoint=checkpoint, output_dir=legacy_package / "wrong.onnx")


def test_parity_config_reads_dedicated_env(monkeypatch, tmp_path):
    empty_report = tmp_path / "empty.json"
    scene_report = tmp_path / "scene.json"
    empty_max_gcds = 129
    empty_max_steps = minimum_empty_action_budget(empty_max_gcds)
    monkeypatch.setenv("ONNX_PARITY_EMPTY_MAX_STEPS", str(empty_max_steps))
    monkeypatch.setenv("ONNX_PARITY_EMPTY_MAX_GCDS", str(empty_max_gcds))
    monkeypatch.setenv("ONNX_PARITY_EMPTY_REPORT", str(empty_report))
    monkeypatch.setenv("ONNX_PARITY_SCENE_MAX_STEPS", "120")
    monkeypatch.setenv("ONNX_PARITY_SCENE_REPORT", str(scene_report))
    monkeypatch.setenv("ONNX_PARITY_TOLERANCE", "0.125")

    config = load_parity_config()

    assert config.empty_max_steps == empty_max_steps
    assert config.empty_max_gcds == empty_max_gcds
    assert config.empty_report_path == empty_report.resolve()
    assert config.scene_max_steps == 120
    assert config.scene_report_path == scene_report.resolve()
    assert config.tolerance == 0.125


def test_parity_config_derives_default_empty_action_budget(monkeypatch):
    monkeypatch.setattr(
        "ccg_models_export.config.config.load_root_dotenv",
        lambda _root: None,
    )
    for name in (
        "ONNX_PARITY_EMPTY_MAX_STEPS",
        "ONNX_PARITY_EMPTY_MAX_GCDS",
        "ONNX_PARITY_TOLERANCE",
    ):
        monkeypatch.delenv(name, raising=False)

    config = load_parity_config()

    assert config.empty_max_gcds == 128
    assert config.empty_max_steps == minimum_empty_action_budget(128) == 544


@pytest.mark.parametrize("value", ["nan", "inf", "-1"])
def test_parity_tolerance_rejects_non_finite_or_negative(monkeypatch, value):
    monkeypatch.setenv("ONNX_PARITY_TOLERANCE", value)

    with pytest.raises(ValueError, match="finite and >= 0"):
        load_parity_config()
