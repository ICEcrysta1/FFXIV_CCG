"""策略清单、模型参数和运行路径解析测试。"""

from dataclasses import asdict
from pathlib import Path

import pytest
import yaml
from ccg_config import policy, project
from ccg_config.policy import (
    HYPER_CONNECTION_CONFIG_FIELDS,
    ModelConfig,
    load_model_config,
    load_policy_config,
    resolve_policy_cache_dir,
    resolve_policy_checkpoint_path,
    resolve_policy_device,
    resolve_policy_grpo_dir,
    resolve_policy_model_config_path,
    resolve_policy_model_identity,
)
from ccg_config.project import PROJECT_ROOT, load_yaml_mapping
from ccg_config.training import load_run_config

_REMOVED_RESIDUAL_MIX_FIELDS = (
    "residual_mix_r_start", "residual_mix_r_end",
    "residual_mix_a_start", "residual_mix_a_end",
)


def _round_trip(tmp_path: Path, config: ModelConfig) -> ModelConfig:
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(asdict(config)), encoding="utf-8")
    return ModelConfig.from_mapping(load_yaml_mapping(path))


def test_artzip_manifest_loads_action_quality_weights():
    root = PROJECT_ROOT
    config = load_policy_config(root / "config/models/black_mage/artzip/config.yaml")

    assert config["action_quality"] == {
        "severity_weights": {"minor": 0.25, "medium": 0.50, "major": 1.00},
    }
    assert "action_quality_config" not in config
    assert {"model", "training", "grpo"} <= config.keys()
    assert "optimizer_config" not in config
    assert config["optimizers"]["bc"]["name"] == "muon"
    assert config["optimizers"]["grpo"]["name"] == "adamw"


def test_action_quality_reference_resolves_relative_to_manifest(tmp_path, monkeypatch):
    config_dir = tmp_path / "model"
    config_dir.mkdir()
    manifest = config_dir / "config.yaml"
    manifest.write_text(
        "action_quality_config: action_quality.yaml\n",
        encoding="utf-8", newline="\n",
    )
    (config_dir / "action_quality.yaml").write_text(
        "action_quality:\n  severity_weights:\n    minor: 0.125\n",
        encoding="utf-8", newline="\n",
    )
    monkeypatch.chdir(tmp_path)

    assert load_policy_config(manifest) == {
        "action_quality": {"severity_weights": {"minor": 0.125}},
    }


def test_existing_config_without_action_quality_reference_remains_supported(tmp_path):
    manifest = tmp_path / "config.yaml"
    manifest.write_text("model_config: model.yaml\n", encoding="utf-8", newline="\n")
    (tmp_path / "model.yaml").write_text(
        "model:\n  d_model: 64\n", encoding="utf-8", newline="\n",
    )

    assert load_policy_config(manifest) == {"model": {"d_model": 64}}


def test_optimizer_reference_resolves_relative_to_manifest_and_merges_training(tmp_path, monkeypatch):
    config_dir = tmp_path / "model"
    config_dir.mkdir()
    manifest = config_dir / "config.yaml"
    manifest.write_text(
        "training_config: training.yaml\noptimizer_config: optimizer.yaml\n",
        encoding="utf-8", newline="\n",
    )
    (config_dir / "training.yaml").write_text(
        "training:\n  batch_size: 4\n", encoding="utf-8", newline="\n",
    )
    (config_dir / "optimizer.yaml").write_text(
        "optimizers:\n  bc:\n    name: muon\n    learning_rate: 0.0002\n"
        "  grpo:\n    name: adamw\n    learning_rate: 0.000003\n",
        encoding="utf-8", newline="\n",
    )
    monkeypatch.chdir(tmp_path)

    assert load_policy_config(manifest) == {
        "training": {"batch_size": 4},
        "optimizers": {
            "bc": {"name": "muon", "learning_rate": 0.0002},
            "grpo": {"name": "adamw", "learning_rate": 0.000003},
        },
    }


def test_optimizer_reference_missing_file_is_not_silently_ignored(tmp_path):
    manifest = tmp_path / "config.yaml"
    manifest.write_text("optimizer_config: missing.yaml\n", encoding="utf-8", newline="\n")

    with pytest.raises(FileNotFoundError, match="missing.yaml"):
        load_policy_config(manifest)


@pytest.mark.parametrize("reference", ["", "   ", False, 7, [], {}])
def test_optimizer_reference_rejects_invalid_paths(tmp_path, reference):
    manifest = tmp_path / "config.yaml"
    manifest.write_text(
        yaml.safe_dump({"optimizer_config": reference}), encoding="utf-8", newline="\n",
    )
    with pytest.raises(ValueError, match="optimizer_config must be a non-empty relative path"):
        load_policy_config(manifest)


def test_optimizer_reference_rejects_non_mapping_file(tmp_path):
    manifest = tmp_path / "config.yaml"
    manifest.write_text("optimizer_config: optimizer.yaml\n", encoding="utf-8", newline="\n")
    (tmp_path / "optimizer.yaml").write_text("- invalid\n", encoding="utf-8", newline="\n")

    with pytest.raises(TypeError, match="optimizer_config must be a mapping"):
        load_policy_config(manifest)


def test_qk_norm_scale_defaults_and_artzip_architecture():
    assert ModelConfig().qk_norm_scale == 1.2
    assert ModelConfig.from_mapping({}).qk_norm_scale == 1.2
    root = PROJECT_ROOT
    config = load_model_config(root / "config/models/black_mage/artzip/model.yaml")
    assert config.qk_norm_scale == 1.2
    assert config.logit_softcap == 15.0
    assert (config.swiglu_limit, config.hc_mult, config.hc_sinkhorn_iters, config.hc_eps) == (
        10.0, 4, 20, 1e-6,
    )
    assert (config.n_layers, config.d_model, config.n_heads, config.num_kv_heads, config.ff_dim) == (6, 384, 6, 1, 1536)


@pytest.mark.parametrize("value", [0.25, 1, 1.2, 2.5, "1.75"])
def test_qk_norm_scale_mapping_and_yaml_round_trip(value, tmp_path):
    config = ModelConfig.from_mapping({"qk_norm_scale": value})
    assert config.qk_norm_scale == float(value)
    assert isinstance(config.qk_norm_scale, float)
    restored = _round_trip(tmp_path, config)
    assert restored == config


def test_qk_norm_scale_direct_constructor_normalizes_numeric_string():
    config = ModelConfig(qk_norm_scale="1.75")
    assert config.qk_norm_scale == 1.75
    assert isinstance(config.qk_norm_scale, float)
    assert config == ModelConfig.from_mapping({"qk_norm_scale": "1.75"})


@pytest.mark.parametrize("value", [True, False, 0, -1, float("nan"), float("inf"), -float("inf"),
                                  "nan", "inf", "-inf", "0", "-0.5", "invalid", None, [], {}])
def test_qk_norm_scale_rejects_invalid_mapping_values(value):
    with pytest.raises(ValueError, match="qk_norm_scale must be finite and positive"):
        ModelConfig.from_mapping({"qk_norm_scale": value})


def test_qk_norm_scale_direct_constructor_rejects_boolean():
    with pytest.raises(ValueError, match="qk_norm_scale must be finite and positive"):
        ModelConfig(qk_norm_scale=True)


@pytest.mark.parametrize("field", _REMOVED_RESIDUAL_MIX_FIELDS)
@pytest.mark.parametrize("value", [True, 1.15])
def test_removed_residual_mix_fields_are_rejected(field, value):
    with pytest.raises(ValueError, match=field):
        ModelConfig.from_mapping({field: value})
    with pytest.raises(TypeError, match=field):
        ModelConfig(**{field: value})


@pytest.mark.parametrize("full_attention_residuals", [False, True])
def test_removed_residual_mix_fields_are_rejected_from_yaml(
    tmp_path, full_attention_residuals,
):
    config_path = tmp_path / "model.yaml"
    config_path.write_text(
        yaml.safe_dump({"model": {
            "residual_mix_r_start": True, "full_attention_residuals": full_attention_residuals,
        }}), encoding="utf-8", newline="\n",
    )
    with pytest.raises(ValueError, match="residual_mix_r_start"):
        load_model_config(config_path)


def test_hyper_connection_and_swiglu_config_round_trip(tmp_path):
    values = {"hc_mult": 4, "hc_sinkhorn_iters": 12, "hc_eps": 1e-5, "swiglu_limit": 8.0}
    config = ModelConfig.from_mapping(values)
    assert all(getattr(config, field) == value for field, value in values.items())
    assert ModelConfig(**values) == config
    assert _round_trip(tmp_path, config) == config


@pytest.mark.parametrize("value", [1, 15.0, 30.0, "7.5", 1e-30, 1e38])
@pytest.mark.parametrize("field", ["logit_softcap"])
def test_positive_fp32_model_parameters_normalize_and_round_trip(value, field, tmp_path):
    config = ModelConfig.from_mapping({field: value})
    assert getattr(config, field) == float(value)
    assert isinstance(getattr(config, field), float)
    assert ModelConfig(**{field: value}) == config
    assert _round_trip(tmp_path, config) == config


@pytest.mark.parametrize("value", [True, False, 0, -1, float("nan"), float("inf"),
                                  -float("inf"), "invalid", None, [], {},
                                  1e-46, 1e-300, 1e39, 1e300])
@pytest.mark.parametrize("field", ["logit_softcap"])
def test_positive_fp32_model_parameters_reject_invalid_values(value, field):
    message = f"model.{field} must be finite and positive within the FP32 normal range"
    with pytest.raises(ValueError) as mapping_error:
        ModelConfig.from_mapping({field: value})
    assert str(mapping_error.value) == message
    with pytest.raises(ValueError) as direct_error:
        ModelConfig(**{field: value})
    assert str(direct_error.value) == message


def test_training_model_defaults_use_root_env_and_model_output_dir(monkeypatch):
    monkeypatch.setenv("TRAINING_MODEL_CHECKPOINT", "best.pt")
    monkeypatch.setenv("FFXIV_JOB_TAG", "black_mage")
    config_path = resolve_policy_model_config_path()
    checkpoint_path = resolve_policy_checkpoint_path()

    assert config_path.name == "config.yaml"
    assert config_path.parent.name == "artzip"
    assert resolve_policy_model_identity(config_path) == ("black_mage", "artzip")
    assert checkpoint_path.parent.name == "artzip_bc"
    assert checkpoint_path.name == "best.pt"


def test_training_device_comes_from_root_env(monkeypatch):
    monkeypatch.setenv("TRAINING_DEVICE", "cpu")

    assert resolve_policy_device() == "cpu"


def test_model_capacity_uses_one_token_budget():
    config = ModelConfig()
    assert config.context_capacity == 1024
    assert config.history_reset_keep == 8
    assert not hasattr(config, "max_history_actions")
    assert not hasattr(config, "scene_capacity")
    assert not hasattr(config, "history_capacity")
    assert ModelConfig.from_mapping(asdict(config)) == config


def test_policy_config_resolvers_select_job_and_variant_from_env_and_cover_path_branches(monkeypatch, tmp_path):
    config_path = tmp_path / "config.yaml"
    payload = {"raw_data_dir": "data", "output_dir": "artifacts/checkpoints"}
    config_path.write_text(yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8")

    assert resolve_policy_model_config_path(config_path) == config_path.resolve()

    monkeypatch.setenv(project.PROJECT_JOB_TAG_ENV, "black_mage")
    monkeypatch.setenv(project.PROJECT_MODEL_VARIANT_ENV, "artzip")
    selected_config = resolve_policy_model_config_path()
    assert selected_config == (PROJECT_ROOT / "config/models/black_mage/artzip/config.yaml").resolve()
    with pytest.raises(FileNotFoundError, match="not found"):
        resolve_policy_model_config_path(tmp_path / "missing.yaml")

    black_mage_config = selected_config
    assert resolve_policy_model_identity(black_mage_config) == ("black_mage", "artzip")

    with pytest.raises(ValueError, match="must live under"):
        resolve_policy_model_identity(tmp_path / "config.yaml")
    with pytest.raises(ValueError, match="cannot derive"):
        resolve_policy_model_identity(
            PROJECT_ROOT / "config/models/config.yaml"
        )
    monkeypatch.setenv(project.PROJECT_JOB_TAG_ENV, "machinist")
    with pytest.raises(ValueError, match="does not match"):
        resolve_policy_model_identity(black_mage_config)

    assert resolve_policy_device(" CPU ") == "cpu"
    with pytest.raises(ValueError, match="must be cuda or cpu"):
        resolve_policy_device("metal")

    monkeypatch.setenv(policy.POLICY_CACHE_ROOT_ENV, str(tmp_path))
    assert resolve_policy_cache_dir("black_mage") == tmp_path / "black_mage" / ".cache"

    output_dir = tmp_path / "checkpoints"
    absolute_checkpoint = tmp_path / "absolute.pt"
    assert resolve_policy_checkpoint_path(
        output_dir,
        str(absolute_checkpoint),
    ) == absolute_checkpoint
    relative_checkpoint = resolve_policy_checkpoint_path(
        output_dir,
        "model.pt",
    )
    assert relative_checkpoint == output_dir / "model.pt"


def test_resolve_policy_checkpoint_path_env_override_and_default(monkeypatch, tmp_path):
    """默认回退 `best.pt`；显式 env 覆盖仍生效，且显式参数优先于 env。"""
    output_dir = tmp_path / "checkpoints"

    monkeypatch.delenv(policy.POLICY_MODEL_CHECKPOINT_ENV, raising=False)
    assert resolve_policy_checkpoint_path(output_dir) == output_dir / "best.pt"

    monkeypatch.setenv(policy.POLICY_MODEL_CHECKPOINT_ENV, "final.pt")
    assert resolve_policy_checkpoint_path(output_dir) == output_dir / "final.pt"
    assert resolve_policy_checkpoint_path(
        output_dir,
        "explicit.pt",
    ) == output_dir / "explicit.pt"


def test_policy_config_resolver_requires_model_variant(monkeypatch):
    """未指定模型变体时不得回退到目录扫描。"""
    monkeypatch.setattr(policy, "load_root_dotenv", lambda: None)
    monkeypatch.setattr(project, "load_root_dotenv", lambda: None)
    monkeypatch.setenv(project.PROJECT_JOB_TAG_ENV, "black_mage")
    monkeypatch.delenv(project.PROJECT_MODEL_VARIANT_ENV, raising=False)

    with pytest.raises(
        ValueError,
        match="missing FFXIV_MODEL_VARIANT",
    ):
        resolve_policy_model_config_path()


@pytest.mark.parametrize("invalid_variant", [".", "..", "nested/artzip", "C:/artzip"])
def test_policy_config_resolver_rejects_variant_path(monkeypatch, invalid_variant):
    """模型变体只能是职业目录下的单级目录名。"""
    monkeypatch.setenv(project.PROJECT_JOB_TAG_ENV, "black_mage")
    monkeypatch.setenv(project.PROJECT_MODEL_VARIANT_ENV, invalid_variant)

    with pytest.raises(ValueError, match="single model variant directory name"):
        resolve_policy_model_config_path()


def test_training_cache_dir_is_scoped_by_job(monkeypatch, tmp_path):
    monkeypatch.setenv("TRAINING_CACHE_ROOT", str(tmp_path))

    assert resolve_policy_cache_dir("black_mage") == tmp_path / "black_mage" / ".cache"


def test_grpo_directory_follows_env_cache_root_and_job(monkeypatch, tmp_path):
    monkeypatch.setenv("TRAINING_CACHE_ROOT", str(tmp_path / "data" / "human" / "job"))

    assert resolve_policy_grpo_dir("black_mage") == (
        tmp_path / "data" / "human" / "job" / "black_mage" / "grpo"
    ).resolve()


@pytest.mark.parametrize("field,value", [("history_reset_keep", True), ("history_reset_keep", 8.5),
                                       ("history_reset_keep", "8"), ("history_reset_keep", 0),
                                       ("history_capacity", 7), ("time_delta_scale", 270)])
def test_model_context_config_is_strict(field, value):
    with pytest.raises(ValueError, match="model"):
        ModelConfig.from_mapping({field: value})


def test_model_context_defaults_and_no_history_boundary():
    assert ModelConfig().history_reset_keep == 8
    assert ModelConfig().context_capacity == 1024
    with pytest.raises(ValueError, match="context_capacity"):
        ModelConfig(context_capacity=16)


@pytest.mark.parametrize("activation", ("gelu", "relu", "swiglu"))
def test_activation_config_and_checkpoint_roundtrip(tmp_path, activation):
    path = tmp_path / "config.yaml"
    path.write_text(
        f'model:\n  transformer_activation: " {activation.upper()} "\n  ff_dim: 3072\n',
        encoding="utf-8", newline="\n",
    )
    config = load_run_config(path).model
    assert config.transformer_activation == activation
    assert config.ff_dim == 3072
    assert ModelConfig.from_saved(asdict(config)) == config


def test_checkpoint_rejects_unknown_activation():
    saved = asdict(ModelConfig())
    saved["transformer_activation"] = "swish"
    with pytest.raises(ValueError, match="transformer_activation must be"):
        ModelConfig.from_saved(saved)


@pytest.mark.parametrize("field", HYPER_CONNECTION_CONFIG_FIELDS)
def test_residual_composition_requires_saved_hyper_connection_fields(field):
    config = asdict(ModelConfig())
    config.pop(field)
    with pytest.raises(ValueError, match="missing hyper-connection fields"):
        ModelConfig.from_saved(config)


@pytest.mark.parametrize("value", [True, 0, float("nan"), float("inf")])
def test_residual_composition_rejects_invalid_saved_epsilon(value):
    config = asdict(ModelConfig())
    config["hc_eps"] = value
    with pytest.raises(ValueError, match="hc_eps"):
        ModelConfig.from_saved(config)
