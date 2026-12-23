"""BC 优化器切换与 checkpoint 连续续训的契约边界。"""

from __future__ import annotations

from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
import torch
from ccg_config.optimizer import OptimizerConfig
from ccg_config.policy import ModelConfig
from ccg_config.training import RunConfig
from ccg_contracts.data_spec import DataSpec
from ccg_contracts.schema import TrainingSchema
from ccg_contracts.skill_vocab import SkillVocab
from ccg_data.encoding.normalizer import Normalizer
from ccg_models.input_contract import ModelInputContract
from ccg_runtime.pytorch.serialization import safe_torch_load

from tests.training._causal_fixtures import make_state_groups
from training.loop.checkpoint import _save_checkpoint, _validate_resume_checkpoint


@pytest.fixture
def resume_context(tmp_path):
    """构造真实输入契约，让测试经过正式续训校验入口。"""
    schema = TrainingSchema(
        serialization_format="test",
        sample_schema_version=1,
        context_schema_version=1,
        scene_context_mode="absolute",
        scene_windows=(),
        state_groups=make_state_groups({"player_state": ("request_state.time_seconds", "b", "c")}, ("a", "b")), state_snapshots=("previous_action_after", "request_state"),
        skill_history_fields=(),
    )
    normalizer = Normalizer()
    normalizer.configure_job_resources("black_mage")
    normalizer = Normalizer.from_contract({
        **normalizer.normalization_contract, "skill_charge_limits": {"a": 2, "b": 2},
    })
    dataset = SimpleNamespace(
        job_tag="black_mage",
        num_actions=2,
        base_state_dim=3, state_dim=schema.state_layout(("a", "b")).state_dim,
        scene_dim=0,
        num_scene_types=0,
        action_keys=("a", "b"),
        skill_feature_names=("potency",),
        action_to_vocab_id=(1, 2),
        action_is_gcd=(True, True),
        schema=schema,
        normalizer=normalizer,
    )
    data_spec = DataSpec.from_dataset(dataset)
    config = RunConfig(
        raw_data_dir=tmp_path / "raw",
        output_dir=tmp_path / "output",
        job_tag="black_mage",
        model_variant="artzip",
        model=ModelConfig(d_model=8, n_layers=1, n_heads=2, ff_dim=16),
    )
    input_contract = ModelInputContract.from_training(
        skill_vocab=SkillVocab.from_entries([(1001, 1), (1002, 2), (900001, 3), (900002, 4)]),
        data_spec=data_spec,
        schema=schema,
        normalizer=normalizer,
    )
    checkpoint = {
        "epoch": 1,
        "model_state_dict": {},
        "optimizer_state_dict": {},
        "model_config": asdict(config.model),
        "data_spec": asdict(data_spec),
        "model_variant": config.model_variant,
        "input_contract": input_contract.to_dict(),
        "run_config": asdict(config),
    }
    return SimpleNamespace(
        config=config,
        dataset=dataset,
        data_spec=data_spec,
        input_contract=input_contract,
        checkpoint=checkpoint,
    )


def _validate(context, *, optimizer=None, force=False):
    config = context.config
    if optimizer is not None:
        config = replace(config, optimizer=optimizer)
    return _validate_resume_checkpoint(
        context.checkpoint,
        data_spec=context.data_spec,
        dataset=context.dataset,
        config=config,
        input_contract=context.input_contract,
        force_resume_data_mismatch=force,
    )


@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("legacy_encoding", ["version_15", "content_layernorm"])
def test_resume_rejects_legacy_input_encoding_even_when_forcing_data_mismatch(
    resume_context, force, legacy_encoding
):
    """数据规模豁免不能绕过输入归一化架构契约。"""
    payload = resume_context.checkpoint["input_contract"]
    if legacy_encoding == "version_15":
        payload["version"] = 15
        message = "unsupported input contract version"
    else:
        payload["token_encoding"].update({
            "skill": "LayerNorm(E[id] + Linear(skill_features))",
            "state": "LayerNorm(Linear(state_values) + Linear(null_mask, bias=False))",
            "scene": "LayerNorm(Linear_by_scene_type(scene_values))",
        })
        payload["token_encoding"].pop("token_normalization")
        message = "token_encoding"
    # 同时制造数据规模差异；即使请求豁免，也必须先拒绝旧输入架构。
    resume_context.checkpoint["run_config"]["max_files"] = 10
    with pytest.raises(ValueError, match=message):
        _validate(resume_context, force=force)


@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("legacy_backbone", ["version_16", "missing", "layernorm", "gamma_rms"])
def test_resume_rejects_legacy_backbone_even_when_forcing_data_mismatch(
    resume_context, force, legacy_backbone
):
    """输入字段相同时，数据规模豁免仍不能跳过主干归一化契约。"""
    payload = resume_context.checkpoint["input_contract"]
    if legacy_backbone == "version_16":
        payload["version"] = 16
        payload["token_encoding"].pop("backbone_normalization")
        message = "unsupported input contract version"
    elif legacy_backbone == "missing":
        payload["token_encoding"].pop("backbone_normalization")
        message = "token_encoding"
    else:
        backbone = payload["token_encoding"]["backbone_normalization"]
        backbone["elementwise_affine"] = True
        if legacy_backbone == "layernorm":
            backbone["type"] = "LayerNorm"
        message = "token_encoding"
    resume_context.checkpoint["run_config"]["max_files"] = 10
    with pytest.raises(ValueError, match=message):
        _validate(resume_context, force=force)


@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("incompatible", ["version_18", "missing_scale", "scale_mismatch"])
def test_resume_cannot_bypass_qk_normalization_contract(resume_context, force, incompatible):
    """数据规模豁免不能绕过 Q/K 算法版本、已保存尺度或架构一致性。"""
    if incompatible == "version_18":
        resume_context.checkpoint["input_contract"]["version"] = 18
        message = "unsupported input contract version"
    elif incompatible == "missing_scale":
        resume_context.checkpoint["model_config"].pop("qk_norm_scale")
        message = "missing model.qk_norm_scale"
    else:
        resume_context.checkpoint["model_config"]["qk_norm_scale"] = 0.7
        message = "model config mismatch"
    resume_context.checkpoint["run_config"]["max_files"] = 10
    with pytest.raises(ValueError, match=message):
        _validate(resume_context, force=force)


def test_resume_preserves_matching_nondefault_qk_scale(resume_context):
    """合法续训沿用 checkpoint 尺度，不补回正式配置的默认 1.2。"""
    model_config = replace(resume_context.config.model, qk_norm_scale=1.7)
    resume_context.config = replace(resume_context.config, model=model_config)
    resume_context.checkpoint["model_config"] = asdict(model_config)
    assert _validate(resume_context) == 1


@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("incompatible", ["version_19", "shared_projection", "missing_cap", "cap_mismatch"])
def test_resume_cannot_bypass_independent_head_and_softcap_contract(resume_context, force, incompatible):
    """数据规模豁免不能把旧共享头或不同 softcap 配置当作同一训练恢复。"""
    if incompatible == "version_19":
        resume_context.checkpoint["input_contract"]["version"] = 19
        message = "unsupported input contract version"
    elif incompatible == "shared_projection":
        resume_context.checkpoint["input_contract"]["token_encoding"]["output_projection"] = (
            "hidden @ E[action_to_vocab_id].T"
        )
        message = "token_encoding"
    elif incompatible == "missing_cap":
        resume_context.checkpoint["model_config"].pop("logit_softcap")
        message = "missing model.logit_softcap"
    else:
        resume_context.checkpoint["model_config"]["logit_softcap"] = 20.0
        message = "model config mismatch"
    resume_context.checkpoint["run_config"]["max_files"] = 10
    with pytest.raises(ValueError, match=message):
        _validate(resume_context, force=force)


def test_resume_preserves_matching_nondefault_logit_softcap(resume_context):
    """合法续训使用保存的 softcap，不回落到本机 YAML 默认值。"""
    model_config = replace(resume_context.config.model, logit_softcap=9.0)
    resume_context.config = replace(resume_context.config, model=model_config)
    resume_context.checkpoint["model_config"] = asdict(model_config)
    assert _validate(resume_context) == 1


@pytest.mark.parametrize("force", [False, True])
def test_resume_rejects_inactive_vocab_row_drift_even_when_outputs_match(resume_context, force):
    resume_context.input_contract = replace(
        resume_context.input_contract,
        skill_vocab_entries=((1001, 1), (1002, 2), (900001, 4), (900002, 3)),
    )
    with pytest.raises(ValueError, match="resume checkpoint skill vocab mismatch.*raw_skill_id=900001"):
        _validate(resume_context, force=force)


@pytest.mark.parametrize("missing_run_config", [False, True])
def test_legacy_adamw_checkpoint_remains_resumable(resume_context, missing_run_config):
    if missing_run_config:
        resume_context.checkpoint.pop("run_config")
    else:
        resume_context.checkpoint["run_config"].pop("optimizer")

    assert _validate(resume_context, force=missing_run_config) == 1


@pytest.mark.parametrize("force", [False, True])
def test_legacy_adamw_checkpoint_cannot_resume_as_muon(resume_context, force):
    resume_context.checkpoint["run_config"].pop("optimizer")

    with pytest.raises(ValueError, match="optimizer mismatch.*新训练"):
        _validate(resume_context, optimizer=OptimizerConfig(name="muon"), force=force)


@pytest.mark.parametrize("saved_name,current_name", [("adamw", "muon"), ("muon", "adamw")])
@pytest.mark.parametrize("force", [False, True])
def test_optimizer_switch_cannot_be_forced_as_data_mismatch(
    resume_context, saved_name, current_name, force
):
    saved_config = resume_context.checkpoint["run_config"]
    saved_config["optimizer"] = asdict(OptimizerConfig(name=saved_name))
    # 同时存在数据差异时，强制续训也不能绕过优化器契约。
    saved_config["max_files"] = 10
    with pytest.raises(ValueError, match="optimizer mismatch.*新训练"):
        _validate(resume_context, optimizer=OptimizerConfig(name=current_name), force=force)


def test_muon_checkpoint_accepts_identical_optimizer_config(resume_context):
    optimizer = OptimizerConfig(name="muon")
    resume_context.checkpoint["run_config"]["optimizer"] = asdict(optimizer)

    assert _validate(resume_context, optimizer=optimizer) == 1


@pytest.mark.parametrize(
    "changed",
    [
        {"momentum": 0.9},
        {"nesterov": False},
        {"ns_steps": 6},
        {"adjust_lr_fn": "original"},
    ],
)
def test_muon_checkpoint_rejects_changed_hyperparameters(resume_context, changed):
    optimizer = OptimizerConfig(name="muon")
    resume_context.checkpoint["run_config"]["optimizer"] = asdict(optimizer)

    with pytest.raises(ValueError, match="optimizer config mismatch.*新训练"):
        _validate(resume_context, optimizer=replace(optimizer, **changed), force=True)


@pytest.mark.parametrize("missing_field", ["momentum", "nesterov", "ns_steps", "adjust_lr_fn"])
def test_muon_checkpoint_rejects_missing_hyperparameters(resume_context, missing_field):
    optimizer = OptimizerConfig(name="muon")
    saved_optimizer = asdict(optimizer)
    saved_optimizer.pop(missing_field)
    resume_context.checkpoint["run_config"]["optimizer"] = saved_optimizer

    with pytest.raises(ValueError, match=f"optimizer config mismatch: {missing_field}"):
        _validate(resume_context, optimizer=optimizer)


def test_adamw_resume_ignores_unused_muon_settings(resume_context):
    optimizer = OptimizerConfig(
        name="adamw", momentum=0.8, nesterov=False, ns_steps=3, adjust_lr_fn="original"
    )

    assert _validate(resume_context, optimizer=optimizer) == 1


@pytest.mark.parametrize(
    ("saved_optimizer", "error_type"),
    [(None, TypeError), ([], TypeError), ({}, ValueError), ({"name": "unknown"}, ValueError)],
)
def test_optimizer_metadata_must_explicitly_describe_supported_optimizer(
    resume_context, saved_optimizer, error_type
):
    resume_context.checkpoint["run_config"]["optimizer"] = saved_optimizer

    with pytest.raises(error_type, match="run_config.optimizer"):
        _validate(resume_context, force=True)


@pytest.mark.parametrize("saved,current", [(False, True), (True, False)])
@pytest.mark.parametrize("force", [False, True])
def test_gradient_precision_switch_requires_new_training(resume_context, saved, current, force):
    """数据规模豁免不能绕过参数与梯度精度的训练模式切换。"""
    resume_context.checkpoint["run_config"]["fp32_gradients"] = saved
    resume_context.checkpoint["run_config"]["max_files"] = 10
    resume_context.config = replace(resume_context.config, fp32_gradients=current)

    with pytest.raises(ValueError, match="fp32_gradients mismatch.*新训练"):
        _validate(resume_context, force=force)


@pytest.mark.parametrize("enabled", [False, True])
def test_matching_gradient_precision_remains_resumable(resume_context, enabled):
    resume_context.checkpoint["run_config"]["fp32_gradients"] = enabled
    resume_context.config = replace(resume_context.config, fp32_gradients=enabled)

    assert _validate(resume_context) == 1


@pytest.mark.parametrize("current", [False, True])
def test_missing_gradient_precision_flag_preserves_legacy_mode(resume_context, current):
    resume_context.checkpoint["run_config"].pop("fp32_gradients")
    resume_context.config = replace(resume_context.config, fp32_gradients=current)

    if current:
        with pytest.raises(ValueError, match="fp32_gradients mismatch.*新训练"):
            _validate(resume_context, force=True)
    else:
        assert _validate(resume_context) == 1


@pytest.mark.parametrize("value", [None, 0, 1, "true", "false", [], {}])
def test_resume_rejects_non_boolean_gradient_precision(resume_context, value):
    resume_context.checkpoint["run_config"]["fp32_gradients"] = value

    with pytest.raises(TypeError, match="run_config.fp32_gradients must be a boolean"):
        _validate(resume_context, force=True)


@pytest.mark.parametrize("value", [None, 0, "invalid", []])
def test_resume_rejects_non_mapping_run_configuration(resume_context, value):
    resume_context.checkpoint["run_config"] = value

    with pytest.raises(TypeError, match="run_config must be a mapping"):
        _validate(resume_context, force=True)


@pytest.mark.parametrize("precision", ["float32", "bf16", "float16"])
@pytest.mark.parametrize("enabled", [False, True])
def test_checkpoint_records_forward_and_parameter_precision(
    resume_context, tmp_path, monkeypatch, precision, enabled,
):
    """保存的前向精度、参数精度与梯度模式分别描述实际训练契约。"""
    config = replace(resume_context.config, precision=precision, fp32_gradients=enabled)
    parameter_precision = "float32" if enabled else precision
    dtype = {"float32": torch.float32, "bf16": torch.bfloat16, "float16": torch.float16}[
        parameter_precision
    ]
    model = torch.nn.Linear(1, 1, dtype=dtype)
    optimizer = torch.optim.AdamW(model.parameters())
    monkeypatch.setattr("training.loop.checkpoint._capture_rng_state", dict)
    path = tmp_path / "checkpoint.pt"

    _save_checkpoint(
        path, model, optimizer, 1, config, resume_context.data_spec, {},
        input_contract=resume_context.input_contract,
    )
    saved = safe_torch_load(path)

    assert saved["training_precision"] == precision
    assert saved["training_parameter_precision"] == parameter_precision
    assert saved["run_config"]["fp32_gradients"] is enabled
    assert saved["run_config"]["raw_data_dir"] == str(config.raw_data_dir)
    assert saved["run_config"]["output_dir"] == str(config.output_dir)
    assert saved["model_state_dict"]["weight"].dtype == dtype


def test_checkpoint_exposes_job_tag_at_top_level(tmp_path):
    from ccg_contracts.data_spec import DataSpec
    from ccg_contracts.output import CANONICAL_CONTEXT_SCHEMA_VERSION
    from ccg_contracts.schema import TRAINING_SAMPLE_SCHEMA_VERSION, TrainingSchema
    from ccg_models.input_contract import ModelInputContract

    from training.loop.checkpoint import _save_checkpoint

    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    config = RunConfig(
        raw_data_dir=tmp_path,
        output_dir=tmp_path,
        job_tag=None,
        model_variant="artzip",
    )
    data_spec = DataSpec(
        job_tag="black_mage",
        num_actions=1,
        state_dim=7,
        base_state_dim=1,
        scene_dim=0,
        skill_feature_dim=1,
        num_scene_types=0,
        action_keys=("fire",),
        action_to_vocab_id=(1,),
        action_is_gcd=(True,),
        skill_feature_names=("id",),
    )
    normalizer = Normalizer()
    normalizer.configure_job_resources("black_mage")
    normalizer = Normalizer.from_contract({
        **normalizer.normalization_contract, "skill_charge_limits": {"fire": 2},
    })
    input_contract = ModelInputContract.from_training(
        skill_vocab=SkillVocab.from_entries([(1001, 1)]),
        data_spec=data_spec,
        schema=TrainingSchema(
            serialization_format="test",
            sample_schema_version=TRAINING_SAMPLE_SCHEMA_VERSION,
            context_schema_version=CANONICAL_CONTEXT_SCHEMA_VERSION,
            scene_context_mode="absolute",
            scene_windows=(),
            state_groups=make_state_groups({"player_state": ("request_state.time_seconds",)}, ("fire",)),
            state_snapshots=("previous_action_after", "request_state"),
            skill_history_fields=("id",),
        ),
        normalizer=normalizer,
    )
    checkpoint_path = tmp_path / "checkpoint.pt"

    _save_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        1,
        config,
        data_spec,
        {},
        input_contract=input_contract,
    )
    payload = safe_torch_load(checkpoint_path)

    assert payload["job_tag"] == "black_mage"
    assert payload["model_variant"] == "artzip"
    assert payload["data_spec"]["job_tag"] == "black_mage"
