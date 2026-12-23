"""BC 运行与优化器配置的默认值、严格校验和 GRPO 隔离测试。"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock

import ccg_training.bc.config as config_module
import pytest
from ccg_config.project import PROJECT_ROOT
from ccg_config.yaml import read_yaml, write_yaml
from ccg_contracts.optimizer import OptimizerConfig
from ccg_contracts.policy import ModelConfig
from ccg_contracts.training import ActionQualityLossConfig, MTPConfig, RunConfig
from ccg_training.bc.config import load_run_config, parse_action_quality_loss_config
from ccg_training.grpo.config import load_grpo_run_config


def _write_config(tmp_path: Path, payload: object) -> Path:
    path = tmp_path / "config.yaml"
    write_yaml(path, payload)
    return path


def test_bc_optimizer_defaults_preserve_adamw(tmp_path):
    direct = RunConfig(raw_data_dir=tmp_path, output_dir=tmp_path, job_tag="black_mage")
    loaded = load_run_config(_write_config(tmp_path, {"training": {}}))

    assert direct.optimizer == loaded.optimizer == OptimizerConfig()
    assert loaded.optimizer.name == "adamw"
    assert loaded.learning_rate == 1e-4
    assert loaded.weight_decay == 0.01
    assert direct.fp32_gradients is loaded.fp32_gradients is False


def test_bc_nested_defaults_are_independent(tmp_path):
    first = RunConfig(raw_data_dir=tmp_path, output_dir=tmp_path, job_tag="black_mage")
    second = RunConfig(raw_data_dir=tmp_path, output_dir=tmp_path, job_tag="black_mage")

    for name in ("runtime_debug", "repetition", "model"):
        assert getattr(first, name) is not getattr(second, name)
    assert first.runtime_debug == second.runtime_debug
    assert first.repetition == second.repetition
    assert first.model == second.model == ModelConfig()


def test_bc_explicit_model_bypasses_default_normalizer(tmp_path, monkeypatch):
    model = ModelConfig(d_model=128)
    load_normalizer = Mock(side_effect=AssertionError("显式模型不应读取默认归一化配置"))
    monkeypatch.setattr(
        "ccg_data.encoding.normalization.load_normalizer_config", load_normalizer,
    )

    config = RunConfig(
        raw_data_dir=tmp_path, output_dir=tmp_path, job_tag="black_mage", model=model,
    )

    assert config.model is model
    load_normalizer.assert_not_called()


@pytest.mark.parametrize("model_raw", [{}, {"d_model": 128}])
def test_bc_loader_preserves_parsed_model_without_default_factory(
    tmp_path, monkeypatch, model_raw,
):
    load_normalizer = Mock(side_effect=AssertionError("模型配置不应读取归一化配置"))
    monkeypatch.setattr(
        "ccg_data.encoding.normalization.load_normalizer_config", load_normalizer,
    )
    monkeypatch.setattr("ccg_training.bc.config.load_root_dotenv", lambda *_: None)
    monkeypatch.setattr(
        "ccg_training.bc.config.load_policy_config", lambda *args, **kwargs: {"model": model_raw},
    )

    loaded = load_run_config(tmp_path / "config.yaml")

    assert loaded.model == ModelConfig.from_mapping(model_raw)
    load_normalizer.assert_not_called()


@pytest.mark.parametrize("enabled", [False, True])
def test_bc_fp32_gradients_preserves_forward_precision(tmp_path, enabled):
    loaded = load_run_config(
        _write_config(tmp_path, {"precision": "bf16", "training": {"fp32_gradients": enabled}})
    )

    assert loaded.fp32_gradients is enabled
    assert loaded.precision == "bf16"


@pytest.mark.parametrize("value", [None, 0, 1, 0.0, 1.0, "true", "false", [], {}])
def test_bc_fp32_gradients_rejects_non_boolean_yaml(tmp_path, value):
    path = _write_config(tmp_path, {"training": {"fp32_gradients": value}})
    with pytest.raises(TypeError, match="training.fp32_gradients must be a boolean"):
        load_run_config(path)


def test_bc_optimizer_reads_explicit_muon_parameters(tmp_path):
    optimizer = {
        "name": "muon",
        "momentum": 0.9,
        "nesterov": False,
        "ns_steps": 3,
        "adjust_lr_fn": "original",
    }
    loaded = load_run_config(
        _write_config(
            tmp_path,
            {"training": {"optimizer": optimizer, "learning_rate": 2e-4, "weight_decay": 0.02}},
        )
    )

    assert asdict(loaded.optimizer) == optimizer
    assert loaded.learning_rate == 2e-4
    assert loaded.weight_decay == 0.02


@pytest.mark.parametrize("name", ["adamw", "muon"])
def test_bc_optimizer_partial_mapping_uses_explicit_algorithm_defaults(tmp_path, name):
    loaded = load_run_config(
        _write_config(tmp_path, {"training": {"optimizer": {"name": name}}})
    )

    assert loaded.optimizer == OptimizerConfig(name=name)
    assert loaded.optimizer.adjust_lr_fn == "match_rms_adamw"


@pytest.mark.parametrize("raw", [None, False, 0, "muon", [], ["muon"]])
def test_bc_optimizer_rejects_non_mapping_sections(tmp_path, raw):
    path = _write_config(tmp_path, {"training": {"optimizer": raw}})
    with pytest.raises(TypeError, match="optimizer must be a mapping"):
        load_run_config(path)


def test_bc_optimizer_rejects_unknown_fields(tmp_path):
    path = _write_config(
        tmp_path,
        {"training": {"optimizer": {"name": "muon", "momentun": 0.9}}},
    )
    with pytest.raises(ValueError, match="unknown fields: momentun"):
        load_run_config(path)


@pytest.mark.parametrize(
    ("field_name", "value", "error_type"),
    [
        ("name", "sgd", ValueError),
        ("name", "Muon", ValueError),
        ("name", None, ValueError),
        ("name", True, ValueError),
        ("name", [], ValueError),
        ("momentum", -0.1, ValueError),
        ("momentum", 1.0, ValueError),
        ("momentum", float("nan"), ValueError),
        ("momentum", float("inf"), ValueError),
        ("momentum", float("-inf"), ValueError),
        ("momentum", "0.95", TypeError),
        ("momentum", True, TypeError),
        ("momentum", None, TypeError),
        ("nesterov", "false", TypeError),
        ("nesterov", 0, TypeError),
        ("nesterov", 1, TypeError),
        ("nesterov", None, TypeError),
        ("ns_steps", 0, ValueError),
        ("ns_steps", 100, ValueError),
        ("ns_steps", 5.0, TypeError),
        ("ns_steps", "5", TypeError),
        ("ns_steps", True, TypeError),
        ("ns_steps", float("nan"), TypeError),
        ("ns_steps", float("inf"), TypeError),
        ("adjust_lr_fn", "auto", ValueError),
        ("adjust_lr_fn", None, ValueError),
        ("adjust_lr_fn", True, ValueError),
        ("adjust_lr_fn", [], ValueError),
    ],
)
def test_bc_optimizer_rejects_invalid_parameters_in_yaml_and_direct_construction(
    tmp_path, field_name, value, error_type
):
    values = {"name": "muon", field_name: value}
    path = _write_config(tmp_path, {"training": {"optimizer": values}})

    with pytest.raises(error_type, match=f"optimizer.{field_name}"):
        load_run_config(path)
    with pytest.raises(error_type, match=f"optimizer.{field_name}"):
        OptimizerConfig(**values)


def test_bc_optimizer_does_not_change_grpo_configuration(tmp_path):
    payload = {
        "training": {"learning_rate": 2e-4, "weight_decay": 0.02},
        "grpo": {
            "optimizer": {"name": "muon", "momentum": 0.8},
            "learning_rate": 3e-6,
            "weight_decay": 0.0,
            "warmup_steps": 6,
        },
    }
    path = _write_config(tmp_path, payload)
    previous_run, previous_grpo = load_grpo_run_config(path)

    payload["training"]["optimizer"] = {"name": "muon"}
    payload["training"]["fp32_gradients"] = True
    _write_config(tmp_path, payload)

    assert load_run_config(path).optimizer.name == "muon"
    assert load_run_config(path).fp32_gradients is True
    assert load_grpo_run_config(path) == (previous_run, previous_grpo)
    assert previous_grpo.optimizer == OptimizerConfig(name="muon", momentum=0.8)
    assert previous_grpo.learning_rate == 3e-6
    assert previous_grpo.weight_decay == 0.0
    assert previous_grpo.warmup_steps == 6


@pytest.mark.parametrize("bc_name,grpo_name", [("muon", "adamw"), ("adamw", "muon")])
def test_central_optimizer_stages_choose_algorithms_independently(tmp_path, bc_name, grpo_name):
    path = _write_config(
        tmp_path,
        {
            "training": {"batch_size": 8},
            "grpo": {"group_size": 4},
            "optimizers": {
                "bc": {
                    "name": bc_name,
                    "learning_rate": 2e-4,
                    "weight_decay": 0.02,
                    "warmup_steps": 7,
                    "momentum": 0.9,
                    "nesterov": False,
                    "ns_steps": 3,
                    "adjust_lr_fn": "original",
                },
                "grpo": {
                    "name": grpo_name,
                    "learning_rate": 3e-6,
                    "weight_decay": 0.03,
                    "warmup_steps": 2,
                    "momentum": 0.8,
                    "nesterov": True,
                    "ns_steps": 6,
                    "adjust_lr_fn": "match_rms_adamw",
                },
            },
        },
    )
    bc = load_run_config(path)
    _, grpo = load_grpo_run_config(path)

    assert bc.optimizer == OptimizerConfig(
        name=bc_name, momentum=0.9, nesterov=False, ns_steps=3, adjust_lr_fn="original"
    )
    assert grpo.optimizer == OptimizerConfig(name=grpo_name, momentum=0.8, ns_steps=6)
    assert (bc.learning_rate, bc.weight_decay, bc.warmup_steps) == (2e-4, 0.02, 7)
    assert (grpo.learning_rate, grpo.weight_decay, grpo.warmup_steps) == (3e-6, 0.03, 2)
    assert bc.batch_size == 8
    assert grpo.group_size == 4


def test_stage_defaults_and_missing_central_stage_preserve_legacy_behavior(tmp_path):
    path = _write_config(tmp_path, {"optimizers": {"bc": {"name": "muon"}}})
    _, grpo = load_grpo_run_config(path)
    assert grpo.optimizer == OptimizerConfig()
    assert (grpo.learning_rate, grpo.weight_decay, grpo.warmup_steps) == (1e-6, 0.0, 20)
    path = _write_config(
        tmp_path,
        {"optimizers": {"grpo": {"name": "muon"}}, "training": {"learning_rate": 0.003}},
    )
    bc = load_run_config(path)
    assert bc.optimizer == OptimizerConfig()
    assert (bc.learning_rate, bc.weight_decay, bc.warmup_steps) == (0.003, 0.01, 500)


@pytest.mark.parametrize("stage,legacy_section", [("bc", "training"), ("grpo", "grpo")])
@pytest.mark.parametrize("field", ["optimizer", "learning_rate", "weight_decay", "warmup_steps"])
def test_central_optimizer_rejects_duplicate_legacy_authority(tmp_path, stage, legacy_section, field):
    duplicate = {"optimizer": {"name": "muon"}, "learning_rate": 0.01, "weight_decay": 0.0, "warmup_steps": 0}
    path = _write_config(
        tmp_path,
        {"optimizers": {stage: {"name": "muon"}}, legacy_section: {field: duplicate[field]}},
    )
    loader = load_run_config if stage == "bc" else load_grpo_run_config
    with pytest.raises(ValueError, match=f"optimizers.{stage} conflicts with {legacy_section}"):
        loader(path)


@pytest.mark.parametrize("stage", ["bc", "grpo"])
@pytest.mark.parametrize(
    "values,field,error_type",
    [
        ({"name": "sgd"}, "name", ValueError),
        ({"momentum": float("nan")}, "momentum", ValueError),
        ({"ns_steps": True}, "ns_steps", TypeError),
        ({"learning_rate": float("nan")}, "learning_rate", ValueError),
        ({"learning_rate": float("inf")}, "learning_rate", ValueError),
        ({"learning_rate": 0.0}, "learning_rate", ValueError),
        ({"learning_rate": True}, "learning_rate", TypeError),
        ({"weight_decay": float("inf")}, "weight_decay", ValueError),
        ({"weight_decay": -0.01}, "weight_decay", ValueError),
        ({"weight_decay": "0.01"}, "weight_decay", TypeError),
        ({"warmup_steps": -1}, "warmup_steps", ValueError),
        ({"warmup_steps": 1.5}, "warmup_steps", ValueError),
        ({"warmup_steps": True}, "warmup_steps", ValueError),
        ({"momentun": 0.9}, "unknown fields", ValueError),
    ],
)
def test_central_optimizer_rejects_invalid_values(tmp_path, stage, values, field, error_type):
    path = _write_config(tmp_path, {"optimizers": {stage: values}})
    loader = load_run_config if stage == "bc" else load_grpo_run_config
    with pytest.raises(error_type, match=field):
        loader(path)


@pytest.mark.parametrize(
    "optimizers,error_type",
    [(None, TypeError), ([], TypeError), ("muon", TypeError),
     ({"bcs": {}}, ValueError), ({"bc": None}, ValueError)],
)
def test_central_optimizer_rejects_invalid_structure(tmp_path, optimizers, error_type):
    path = _write_config(tmp_path, {"optimizers": optimizers})
    with pytest.raises(error_type, match="optimizers"):
        load_run_config(path)


def test_artzip_optimizer_settings_are_centralized():
    model_dir = PROJECT_ROOT / "config/models/black_mage/artzip"
    raw_training = read_yaml(model_dir / "training.yaml")["training"]
    raw_grpo = read_yaml(model_dir / "grpo.yaml")["grpo"]
    fields = {"optimizer", "learning_rate", "weight_decay", "warmup_steps"}
    assert not fields.intersection(raw_training)
    assert not fields.intersection(raw_grpo)

    bc = load_run_config(model_dir / "config.yaml")
    _, grpo = load_grpo_run_config(model_dir / "config.yaml")
    assert bc.optimizer == OptimizerConfig(name="muon")
    assert grpo.optimizer == OptimizerConfig(name="adamw")
    assert (bc.learning_rate, bc.weight_decay, bc.warmup_steps) == (1e-4, 0.125, 500)
    assert (grpo.learning_rate, grpo.weight_decay, grpo.warmup_steps) == (1e-6, 0.0, 20)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (["invalid"], "training config must be a mapping"),
        ({"model": [1]}, "model and training config sections must be mappings"),
        ({"training": [1]}, "model and training config sections must be mappings"),
        ({"model": {"state_dim": 1}}, "cache-derived dimensions"),
        ({"model": {"pair_embedding_dim": 0}}, "model.pair_embedding_dim is removed"),
        ({"model": {"pair_embedding_dim": 192}}, "model.pair_embedding_dim is removed"),
        (
            {"model": {"n_heads": 6, "num_kv_heads": 4}},
            "model.n_heads must be divisible by model.num_kv_heads",
        ),
        ({"model": {"transformer_activation": "swish"}}, "transformer_activation must be gelu, relu or swiglu"),
        ({"model": {"ff_dim": 0}}, "model.ff_dim must be positive"),
        (
            {
                "model": {
                    "full_attention_residuals": True,
                    "transformer_norm_first": False,
                }
            },
            "requires transformer_norm_first=true",
        ),
        (
            {"model": {"full_attention_residuals": "maybe"}},
            "model.full_attention_residuals must be a boolean",
        ),
        (
            {"model": {"full_attention_residuals": 2}},
            "model.full_attention_residuals must be a boolean",
        ),
        (
            {"model": {"position_encoding": "absolute"}},
            "model.position_encoding is removed",
        ),
        (
            {"model": {"max_sequence_length": 128}},
            "model.max_sequence_length is removed",
        ),
        (
            {"model": {"max_history": 128}},
            "model.max_history is removed",
        ),
        (
            {"model": {"context_capacity": -1}},
            "model.context_capacity must be a non-negative integer",
        ),
        ({"model": {"context_capacity": True}}, "model.context_capacity must be a non-negative integer"),
        ({"model": {"context_capacity": 16}}, "model.context_capacity must be >= 2"),
        ({"model": {"history_reset_keep": 0}}, "model.history_reset_keep must be >= 1"),
        ({"model": {"history_capacity": 300}}, "removed model capacity options: history_capacity"),
        ({"model": {"scene_capacity": 200}}, "removed model capacity options: scene_capacity"),
        ({"model": {"max_history_actions": 128}}, "model.max_history_actions is removed"),
        (
            {"model": {"scorer_use_raw_projection": True}},
            "removed model options",
        ),
        (
            {"training": {"max_history": 128}},
            "training.max_history is removed",
        ),
        ({"training": {"num_workers": -1}}, "num_workers must be >= 0"),
        ({"training": {"prefetch_factor": 0}}, "prefetch_factor must be >= 1"),
        ({"training": {"compiled_cache_shard_size": 0}}, "compiled_cache_shard_size must be >= 1"),
        ({"training": {"compiled_cache_max_shards": 0}}, "compiled_cache_max_shards must be >= 1"),
        ({"training": {"compiled_cache_workers": 4}}, "CONVERT_FFLOGS_WORKERS"),
        ({"training": {"history_truncation": [1]}}, "history_truncation must be a mapping"),
        ({"training": {"history_truncation": {"probability": 1.1}}}, "probability must be between 0 and 1"),
        ({"training": {"history_truncation": {"min_recent": 0}}}, "history_min_recent must be >= 1"),
        ({"training": {"candidate_shuffle": [1]}}, "removed training options"),
        ({"training": {"candidate_shuffle": {"probability": -0.1}}}, "removed training options"),
        ({"training": {"value_preference": [1]}}, "value_preference must be a mapping"),
        ({"training": {"value_preference": {"loss_weight": -1}}}, "loss_weight must be >= 0"),
        ({"training": {"value_preference": {"margin_scale": 0}}}, "margin_scale must be > 0"),
        ({"training": {"pps": [1]}}, "training.pps must be a mapping"),
        ({"training": {"ppg": {"enabled": False}}}, "training.ppg 已移除"),
        ({"training": {"pps": {"gcd_count": 128}}}, "training.pps.gcd_count 已移除"),
        ({"training": {"max_files": 0}}, "max_files must be >= 1 or null"),
        ({"training": {"max_files": -3}}, "max_files must be >= 1 or null"),
        (
            {"training": {"max_files": True}},
            "max_files must be a positive integer or null",
        ),
        (
            {"training": {"max_files": "many"}},
            "max_files must be a positive integer or null",
        ),
        (
            {"training": {"max_files": 1.9}},
            "max_files must be a positive integer or null",
        ),
        (
            {"training": {"max_files": 1.0}},
            "max_files must be a positive integer or null",
        ),
        (
            {"training": {"max_files": "12"}},
            "max_files must be a positive integer or null",
        ),
        ({"training": {"validation_files": 0}}, "validation_files must be a positive integer"),
        ({"training": {"validation_files": True}}, "validation_files must be a positive integer"),
        ({"training": {"validation_files": 1.5}}, "validation_files must be a positive integer"),
        ({"training": {"precision": "int8"}}, "precision must be one of"),
    ],
)
def test_load_run_config_rejects_invalid_values(tmp_path, payload, message):
    error_type = TypeError if message in {
        "training config must be a mapping",
        "model and training config sections must be mappings",
        "history_truncation must be a mapping",
        "value_preference must be a mapping",
        "training.pps must be a mapping",
    } else ValueError
    with pytest.raises(error_type, match=message):
        load_run_config(_write_config(tmp_path, payload))


def test_load_run_config_parses_max_files(tmp_path: Path):
    """training.max_files 只限制训练文件数，验证文件数单独配置。"""
    unlimited = load_run_config(
        _write_config(tmp_path, {"training": {"max_files": None}})
    )
    assert unlimited.max_files is None

    limited = load_run_config(
        _write_config(tmp_path, {"training": {"max_files": 12}})
    )
    assert limited.max_files == 12
    assert limited.validation_files == 100
    fixed_validation = load_run_config(
        _write_config(tmp_path, {"training": {"max_files": 12, "validation_files": 20}})
    )
    assert fixed_validation.max_files == 12
    assert fixed_validation.validation_files == 20


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("true", True),
        ("YES", True),
        ("1", True),
        (1, True),
        ("false", False),
        (" No ", False),
        ("0", False),
        (0, False),
    ],
)
def test_load_run_config_parses_full_attention_residuals_string_aliases(
    tmp_path: Path,
    raw_value: object,
    expected: bool,
):
    config = load_run_config(
        _write_config(tmp_path, {"model": {"full_attention_residuals": raw_value}})
    )

    assert config.model.full_attention_residuals is expected


def test_load_run_config_parses_pps_settings(tmp_path, monkeypatch):
    monkeypatch.delenv(config_module.VAL_PPS_USE_KV_CACHE_ENV, raising=False)
    monkeypatch.setattr(config_module, "load_root_dotenv", lambda: None)
    defaults = load_run_config(_write_config(tmp_path, {})).pps
    assert defaults.duration_seconds == 300.0
    assert defaults.normalization == 400.0
    config = load_run_config(
        _write_config(
            tmp_path,
            {"training": {"pps": {"enabled": False, "duration_seconds": 64.5, "normalization": 800}}},
        )
    )

    assert config.pps.enabled is False
    assert config.pps.duration_seconds == 64.5
    assert config.pps.normalization == pytest.approx(800.0)
    assert config.pps.use_kv_cache is False


@pytest.mark.parametrize("field", ("duration_seconds", "normalization"))
@pytest.mark.parametrize("value", (0, -1, float("nan"), float("inf"), True, "1"))
def test_load_run_config_rejects_invalid_pps_values(tmp_path, field, value):
    path = _write_config(tmp_path, {"training": {"pps": {field: value}}})
    with pytest.raises(TypeError if isinstance(value, (bool, str)) else ValueError, match=field):
        load_run_config(path)


def test_load_run_config_reads_val_pps_kv_cache_from_dotenv(tmp_path, monkeypatch):
    monkeypatch.setattr("ccg_config.project.PROJECT_ROOT", tmp_path)
    monkeypatch.delenv(config_module.VAL_PPS_USE_KV_CACHE_ENV, raising=False)
    (tmp_path / ".env").write_text(
        f"{config_module.VAL_PPS_USE_KV_CACHE_ENV}=true\n", encoding="utf-8", newline="\n"
    )
    path = _write_config(tmp_path, {})

    assert load_run_config(path).pps.use_kv_cache is True

    monkeypatch.setenv(config_module.VAL_PPS_USE_KV_CACHE_ENV, "false")
    assert load_run_config(path).pps.use_kv_cache is False
    monkeypatch.delenv(config_module.VAL_PPS_USE_KV_CACHE_ENV)


@pytest.mark.parametrize("value", ["TRUE", "yes", "1", "false", "No", "0"])
def test_load_run_config_parses_val_pps_kv_cache_env(tmp_path, monkeypatch, value):
    monkeypatch.setattr(config_module, "load_root_dotenv", lambda: None)
    monkeypatch.setenv(config_module.VAL_PPS_USE_KV_CACHE_ENV, value)
    config = load_run_config(_write_config(tmp_path, {}))
    assert config.pps.use_kv_cache is (value.lower() in {"true", "yes", "1"})


def test_load_run_config_rejects_invalid_val_pps_kv_cache_env(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module, "load_root_dotenv", lambda: None)
    monkeypatch.setenv(config_module.VAL_PPS_USE_KV_CACHE_ENV, "maybe")
    with pytest.raises(ValueError, match=config_module.VAL_PPS_USE_KV_CACHE_ENV):
        load_run_config(_write_config(tmp_path, {}))


def test_job_model_config_loads_training_precision(tmp_path):
    config_path = _write_config(tmp_path, {
        "raw_data_dir": "data/human/job/black_mage/raw/FRU",
        "output_dir": "artifacts/checkpoints/test",
        "model": {"d_model": 192, "full_attention_residuals": True},
        "training": {"precision": "bf16"},
    })

    config = load_run_config(config_path)

    assert config.precision == "bf16"
    assert config.model.d_model == 192
    assert config.model.full_attention_residuals is True
    assert config.model.transformer_norm_first is True
    assert config.model.transformer_activation == "gelu"


def test_job_model_config_loads_ffn_activation_checkpoint_switch(tmp_path):
    config_path = _write_config(tmp_path, {
        "raw_data_dir": "data/human/job/black_mage/raw/FRU",
        "training": {"activation_checkpoint_ffn": True},
    })

    config = load_run_config(config_path)

    assert config.activation_checkpoint_ffn is True


def test_job_model_config_loads_attention_activation_checkpoint_switch(tmp_path):
    config_path = _write_config(tmp_path, {
        "raw_data_dir": "data/human/job/black_mage/raw/FRU",
        "training": {"activation_checkpoint_attention": True},
    })

    config = load_run_config(config_path)

    assert config.activation_checkpoint_attention is True
    assert config.activation_checkpoint_attention_block is False


def test_job_model_config_loads_attention_checkpoint_block_switch(tmp_path):
    config_path = _write_config(tmp_path, {
        "raw_data_dir": "data/human/job/black_mage/raw/FRU",
        "training": {"activation_checkpoint_attention": True, "activation_checkpoint_attention_block": True},
    })

    config = load_run_config(config_path)

    assert config.activation_checkpoint_attention_block is True


def test_job_model_config_loads_runtime_debug_switch(tmp_path):
    config_path = _write_config(tmp_path, {
        "raw_data_dir": "data/human/job/black_mage/raw/FRU",
        "training": {
            "runtime_debug": {
                "enabled": True,
                "max_steps": 3,
                "synchronize": False,
                "output_filename": "memory-debug.jsonl",
            },
        },
    })

    config = load_run_config(config_path)

    assert config.runtime_debug.enabled is True
    assert config.runtime_debug.max_steps == 3
    assert config.runtime_debug.synchronize is False
    assert config.runtime_debug.output_filename == "memory-debug.jsonl"


def test_black_mage_artzip_uses_current_mainline_architecture():
    config = load_run_config(Path("config/models/black_mage/artzip/config.yaml"))

    assert config.model.d_model == 384
    assert config.model.n_layers == 6
    assert config.model.n_heads == 6
    assert config.model.num_kv_heads == 1
    assert config.model.ff_dim == 1536
    assert config.model.transformer_norm_first is True
    assert config.model.transformer_activation == "swiglu"
    assert config.model.context_capacity == 512
    assert config.model.full_attention_residuals is False
    assert "candidate_shuffle_enabled" not in config.__dict__
    assert "candidate_order_file" not in config.__dict__


def test_job_model_config_loads_history_truncation_switch(tmp_path):
    config_path = _write_config(tmp_path, {
        "raw_data_dir": "data/human/job/black_mage/raw/FRU",
        "training": {"history_truncation": {"enabled": True, "probability": 0.25, "min_recent": 2}},
    })

    config = load_run_config(config_path)

    assert config.history_truncation_enabled is True
    assert config.history_truncation_probability == 0.25
    assert config.history_min_recent == 2


def test_job_model_config_rejects_removed_candidate_shuffle(tmp_path):
    config_path = _write_config(tmp_path, {
        "raw_data_dir": "data/human/job/black_mage/raw/FRU",
        "training": {"candidate_shuffle": {"enabled": False}},
    })
    with pytest.raises(ValueError, match="candidate_shuffle"):
        load_run_config(config_path)


def test_job_model_config_rejects_removed_candidate_order(tmp_path):
    config_path = _write_config(tmp_path, {
        "raw_data_dir": "data/human/job/black_mage/raw/FRU",
        "training": {"candidate_order_file": "candidate_order.yaml"},
    })
    with pytest.raises(ValueError, match="candidate_order_file"):
        load_run_config(config_path)


def test_job_model_config_loads_value_preference_switch(tmp_path):
    config_path = _write_config(tmp_path, {
        "raw_data_dir": "data/human/job/black_mage/raw/FRU",
        "training": {"value_preference": {"enabled": True, "loss_weight": 0.1, "margin_scale": 0.5}},
    })

    config = load_run_config(config_path)

    assert config.value_preference.enabled is True
    assert config.value_preference.loss_weight == 0.1
    assert config.value_preference.margin_scale == 0.5


def test_bc_mtp_defaults_and_overrides(tmp_path):
    defaults = load_run_config(_write_config(tmp_path, {"training": {}}))
    assert defaults.mtp == MTPConfig(enabled=False, depth=2, peak_weight=0.3, final_weight=0.1)

    mtp = {"enabled": True, "depth": 3, "peak_weight": 0.2, "final_weight": 0.2}
    loaded = load_run_config(_write_config(tmp_path, {"training": {"mtp": mtp}}))
    assert loaded.mtp == MTPConfig(**mtp)


@pytest.mark.parametrize(("mtp", "error"), [
    (False, TypeError),
    ({"enabled": "true"}, TypeError),
    ({"depth": True}, TypeError),
    ({"depth": 1.5}, TypeError),
    ({"depth": 0}, ValueError),
    ({"peak_weight": True}, TypeError),
    ({"peak_weight": float("inf")}, ValueError),
    ({"final_weight": 0}, ValueError),
    ({"final_weight": float("nan")}, ValueError),
    ({"peak_weight": 0.1, "final_weight": 0.2}, ValueError),
])
def test_bc_mtp_rejects_invalid_settings(tmp_path, mtp, error):
    path = _write_config(tmp_path, {"training": {"mtp": mtp}})
    with pytest.raises(error, match="training.mtp"):
        load_run_config(path)


def test_job_model_config_loads_repetition_policy(tmp_path):
    config_path = _write_config(tmp_path, {
        "raw_data_dir": "data/human/job/black_mage/raw/FRU",
        "training": {"repetition": {"mode": "whitelist", "skills": ["fire_iv", "flare"], "penalty": 1.25}},
    })

    config = load_run_config(config_path)

    assert config.repetition.mode == "whitelist"
    assert config.repetition.skills == ("fire_iv", "flare")
    assert config.repetition.penalty == 1.25


def test_job_model_config_loads_bounded_compiled_cache(tmp_path):
    config_path = _write_config(tmp_path, {
        "raw_data_dir": "data/human/job/black_mage/raw/FRU",
        "training": {"compiled_cache_shard_size": 128, "compiled_cache_max_shards": 3},
    })

    config = load_run_config(config_path)

    assert config.compiled_cache_shard_size == 128
    assert config.compiled_cache_max_shards == 3


def test_quality_config_uses_current_manifest_for_curve_and_severity():
    path = Path("config/models/black_mage/artzip/config.yaml")
    config = load_run_config(path)
    training = read_yaml(path.with_name("training.yaml"))["training"]
    assert config.action_quality_loss == ActionQualityLossConfig(
        enabled=training["action_quality_loss"]["enabled"],
        scale=0.6,
        exponent=4.0,
        severity_weights=(0.25, 0.5, 1.0),
    )


def test_quality_config_rejects_invalid_curve_or_missing_severity():
    with pytest.raises(ValueError, match="function"):
        parse_action_quality_loss_config(
            {"action_quality_loss": {"percentile_decay": {"function": "unknown"}}},
            {"severity_weights": {"minor": 0.25, "medium": 0.5, "major": 1.0}},
        )
    with pytest.raises(TypeError, match="severity_weights.major"):
        parse_action_quality_loss_config(
            {"action_quality_loss": {"percentile_decay": {
                "function": "exp_negative_power", "scale": 0.6, "exponent": 4
            }}},
            {"severity_weights": {"minor": 0.25, "medium": 0.5}},
        )
