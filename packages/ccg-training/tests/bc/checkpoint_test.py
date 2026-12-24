"""BC 优化器切换与 checkpoint 连续续训的契约边界。"""

from __future__ import annotations

import logging
from contextlib import nullcontext
from dataclasses import asdict, replace
from types import SimpleNamespace

import ccg_training.bc.checkpoint as checkpoint_module
import pytest
from ccg_contracts.data_spec import DataSpec
from ccg_contracts.optimizer import OptimizerConfig
from ccg_contracts.policy import ModelConfig
from ccg_contracts.schema import TrainingSchema
from ccg_contracts.skill_vocab import SkillVocab
from ccg_contracts.training import MTPConfig, RunConfig
from ccg_data.encoding.normalizer import Normalizer
from ccg_fixtures.model import (
    make_state_groups,
    make_training_dataset,
)
from ccg_kernels.adamw.optimizer import build_adamw
from ccg_kernels.pytorch.backend import nn, torch
from ccg_kernels.pytorch.serialization import safe_torch_load, write_pt
from ccg_models.checkpoint import ModelCheckpoint
from ccg_models.input_contract import ModelInputContract
from ccg_training.bc import trainer
from ccg_training.bc.checkpoint import _save_checkpoint, _validate_resume_checkpoint


@pytest.fixture
def resume_context(tmp_path):
    """构造真实输入契约，让测试经过正式续训校验入口。"""
    schema = TrainingSchema(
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
    dataset.skill_vocab = input_contract.create_skill_vocab()
    checkpoint = {
        "epoch": 1,
        "model_state_dict": {},
        "optimizer_state_dict": {},
        "model_config": asdict(config.model),
        "data_spec": asdict(data_spec),
        "model_variant": config.model_variant,
        "input_contract": input_contract.to_dict(),
        "training_supervision": "dense",
        "run_config": asdict(config),
        "metrics": {
            "loss": 1.0,
            "cross_entropy_loss": 1.0,
            "value_preference_loss": 0.2,
            "top1_accuracy": 0.7,
            "top3_accuracy": 0.9,
        },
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
    epoch, _ = _validate_resume_checkpoint(
        context.checkpoint,
        data_spec=context.data_spec,
        dataset=context.dataset,
        config=config,
        input_contract=context.input_contract,
        force_resume_data_mismatch=force,
    )
    return epoch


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


@pytest.mark.parametrize("force", [False, True])
def test_resume_rejects_checkpoint_without_dense_supervision(resume_context, force):
    resume_context.checkpoint.pop("training_supervision")
    with pytest.raises(ValueError, match="training_supervision mismatch.*新训练"):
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


def test_legacy_checkpoint_only_resumes_without_mtp(resume_context):
    resume_context.checkpoint["run_config"].pop("mtp")
    assert _validate(resume_context) == 1
    resume_context.config = replace(resume_context.config, mtp=MTPConfig(enabled=True))
    with pytest.raises(ValueError, match="mtp.enabled"):
        _validate(resume_context, force=True)


def test_resume_requires_matching_mtp_structure_and_weights(resume_context):
    mtp = MTPConfig(enabled=True)
    resume_context.checkpoint["run_config"]["mtp"] = asdict(mtp)
    with pytest.raises(ValueError, match="mtp.enabled"):
        _validate(resume_context, force=True)
    resume_context.config = replace(resume_context.config, mtp=replace(mtp, depth=1))
    with pytest.raises(ValueError, match="mtp.depth"):
        _validate(resume_context, force=True)
    resume_context.config = replace(resume_context.config, mtp=mtp)
    with pytest.raises(TypeError, match="mtp_state_dict"):
        _validate(resume_context, force=True)


@pytest.mark.parametrize("fp32_gradients", [False, True])
def test_mtp_checkpoint_keeps_policy_loadable_and_resumes_training(
    resume_context, tmp_path, monkeypatch, fp32_gradients,
):
    config = replace(
        resume_context.config, mtp=MTPConfig(enabled=True),
        pps=replace(resume_context.config.pps, enabled=False),
        precision="bf16", fp32_gradients=fp32_gradients,
    )
    dataset = make_training_dataset()
    dataset.skill_vocab = resume_context.dataset.skill_vocab
    metrics = resume_context.checkpoint["metrics"]
    monkeypatch.setattr(trainer, "build_dataloaders", lambda *_a, **_kw: ([0], [0], dataset, dataset))
    monkeypatch.setattr(trainer, "validate", lambda *_a, **_kw: metrics)

    def train_epoch(model, _loader, optimizer, scheduler, *_args, epoch, **_kwargs):
        if epoch == 1:
            for parameter in model.mtp.parameters():
                parameter.grad = torch.ones_like(parameter)
            optimizer.step()
            scheduler.step()
        else:
            torch.testing.assert_close(model.mtp.state_dict(), saved["mtp_state_dict"], rtol=0, atol=0)
            assert len(optimizer.state) == len(list(model.mtp.parameters()))
        return metrics

    monkeypatch.setattr(trainer, "train_epoch", train_epoch)
    paths = {"raw_paths": [tmp_path / "raw"], "validation_paths": [tmp_path / "val"]}
    trainer.run_training(config, **paths, device_name="cpu", max_epochs=1)
    path = config.output_dir / "final.pt"
    saved = safe_torch_load(path)
    policy = ModelCheckpoint.from_mapping(saved).load_model(parameter_dtype=torch.float32)
    assert policy.state_dict().keys() == saved["model_state_dict"].keys()
    assert saved["mtp_state_dict"]
    trainer.run_training(
        replace(config, seed=config.seed + 1), **paths, device_name="cpu", max_epochs=2, resume_path=path,
    )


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
    optimizer = build_adamw(model, learning_rate=0.001, weight_decay=0.01)
    monkeypatch.setattr("ccg_training.bc.checkpoint._capture_rng_state", dict)
    path = tmp_path / "checkpoint.pt"

    _save_checkpoint(
        path, model, optimizer, 1, config, resume_context.data_spec, {},
        input_contract=resume_context.input_contract,
    )
    saved = safe_torch_load(path)

    assert saved["epoch"] == 1
    assert saved["job_tag"] == "black_mage"
    assert saved["model_variant"] == "artzip"
    assert saved["data_spec"]["num_actions"] == 2
    assert saved["input_contract"]["normalizer"]["config"]["time_scale"] == 270.0
    assert saved["training_precision"] == precision
    assert saved["training_parameter_precision"] == parameter_precision
    assert saved["run_config"]["fp32_gradients"] is enabled
    assert saved["run_config"]["raw_data_dir"] == str(config.raw_data_dir)
    assert saved["run_config"]["output_dir"] == str(config.output_dir)
    assert saved["model_state_dict"]["weight"].dtype == dtype
    assert "mtp_state_dict" not in saved


def test_checkpoint_exposes_job_tag_at_top_level(tmp_path):

    model = torch.nn.Linear(1, 1)
    optimizer = build_adamw(model, learning_rate=0.001, weight_decay=0.01)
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
    assert payload["training_supervision"] == "dense"
    assert payload["data_spec"]["job_tag"] == "black_mage"


def test_checkpoint_save_rejects_missing_model_variant(tmp_path):
    config = RunConfig(raw_data_dir=tmp_path, output_dir=tmp_path, job_tag=None)

    with pytest.raises(ValueError, match="checkpoint model_variant must be configured"):
        checkpoint_module._save_checkpoint(
            tmp_path / "checkpoint.pt",
            None,
            None,
            1,
            config,
            None,
            {},
            input_contract=None,
        )


def test_best_metric_key_uses_requested_tie_break_order():
    base = {
        "top1_accuracy": 0.8,
        "top3_accuracy": 0.9,
        "value_preference_loss": 0.3,
        "top1_val_pps_average": 0.75,
    }
    better_top3 = {**base, "top3_accuracy": 0.95}
    better_value_loss = {**better_top3, "value_preference_loss": 0.1}

    assert checkpoint_module._best_metric_key(
        better_top3,
        pps_enabled=True,
    ) > checkpoint_module._best_metric_key(base, pps_enabled=True)
    assert checkpoint_module._best_metric_key(
        better_value_loss,
        pps_enabled=True,
    ) > checkpoint_module._best_metric_key(better_top3, pps_enabled=True)


def test_load_resume_checkpoint_rejects_missing_and_non_mapping(tmp_path):
    with pytest.raises(FileNotFoundError, match="resume checkpoint not found"):
        checkpoint_module._load_resume_checkpoint(tmp_path / "missing.pt")

    invalid = tmp_path / "invalid.pt"
    write_pt(invalid, [])
    with pytest.raises(TypeError, match="resume checkpoint must be a mapping"):
        checkpoint_module._load_resume_checkpoint(invalid)


@pytest.mark.parametrize(
    ("field", "value", "message", "error_type"),
    [
        ("data_spec", {"job_tag": "black_mage", "state_dim": 999}, "training data spec mismatch", ValueError),
        ("model_config", {"d_model": 999}, "d_model must be positive and divisible", ValueError),
        ("model_config", {"d_model": 16}, "resume checkpoint model config mismatch", ValueError),
        ("model_config", {"transformer_activation": "swiglu"}, "resume checkpoint model config mismatch", ValueError),
        ("training_precision", "bf16", "resume checkpoint training precision mismatch", ValueError),
        ("training_supervision", "single", "resume checkpoint training_supervision mismatch", ValueError),
        ("model_variant", None, "resume checkpoint missing model_variant", ValueError),
        ("model_variant", "other_variant", "resume checkpoint model variant mismatch", ValueError),
        ("model_config", {"scorer_use_raw_projection": False, "scorer_use_candidate_hidden": True}, "removed model options", ValueError),
        ("model_config", {"position_id_semantics": "candidate_block_shared"}, "removed model options", ValueError),
        ("epoch", None, "resume checkpoint epoch must be an integer", ValueError),
        ("epoch", "not-an-int", "resume checkpoint epoch must be an integer", ValueError),
        ("epoch", True, "resume checkpoint epoch must be an integer", TypeError),
        ("epoch", 0, "resume checkpoint epoch must be >= 1", ValueError),
    ],
)
def test_validate_resume_checkpoint_rejects_contract_mismatches(
    resume_context, field, value, message, error_type,
):
    checkpoint = dict(resume_context.checkpoint)
    if field == "model_variant" and value is None:
        checkpoint.pop(field)
    elif isinstance(value, dict):
        checkpoint[field] = {**checkpoint[field], **value}
    else:
        checkpoint[field] = value

    with pytest.raises(error_type, match=message):
        checkpoint_module._validate_resume_checkpoint(
            checkpoint,
            data_spec=resume_context.data_spec,
            dataset=resume_context.dataset,
            config=resume_context.config,
            input_contract=resume_context.input_contract,
        )


@pytest.mark.parametrize(
    ("run_config", "max_files", "force", "field"),
    [
        pytest.param({"max_files": 1280}, None, False, "max_files", id="limited-to-unlimited"),
        pytest.param({"max_files": None}, 1280, False, "max_files", id="unlimited-to-limited"),
        pytest.param(None, None, False, "max_files", id="legacy-unknown"),
        pytest.param({"validation_files": 101}, None, False, "validation_files", id="validation-count"),
        pytest.param({"max_files": 1280}, None, True, "max_files", id="force-limited-to-unlimited"),
        pytest.param(None, None, True, "max_files", id="force-legacy-unknown"),
    ],
)
def test_validate_resume_checkpoint_checks_saved_data_counts(
    resume_context, caplog, run_config, max_files, force, field,
):
    checkpoint = dict(resume_context.checkpoint)
    if run_config is None:
        checkpoint.pop("run_config")
    else:
        checkpoint["run_config"] = {**checkpoint["run_config"], **run_config}
    config = replace(resume_context.config, max_files=max_files)
    message = f"resume checkpoint {field} mismatch"

    with caplog.at_level(logging.WARNING), (nullcontext() if force else pytest.raises(ValueError, match=message)):
        checkpoint_module._validate_resume_checkpoint(
            checkpoint,
            data_spec=resume_context.data_spec,
            dataset=resume_context.dataset,
            config=config,
            input_contract=resume_context.input_contract,
            force_resume_data_mismatch=force,
        )

    if force:
        assert any(message in record.getMessage() for record in caplog.records)


def test_validate_resume_checkpoint_accepts_explicit_unlimited_max_files(resume_context):
    checkpoint = dict(resume_context.checkpoint)
    checkpoint["run_config"] = {
        "max_files": None,
        "validation_files": resume_context.config.validation_files,
    }

    checkpoint_module._validate_resume_checkpoint(
        checkpoint,
        data_spec=resume_context.data_spec,
        dataset=resume_context.dataset,
        config=resume_context.config,
        input_contract=resume_context.input_contract,
    )


def test_run_training_rejects_resume_at_configured_epoch_limit(tmp_path, monkeypatch, resume_context):
    checkpoint_path = tmp_path / "resume.pt"
    write_pt(checkpoint_path, resume_context.checkpoint)
    monkeypatch.setattr(
        trainer,
        "build_dataloaders",
        lambda *_args, **_kwargs: ([0], [0], resume_context.dataset, resume_context.dataset),
    )

    with pytest.raises(ValueError, match="already reached epoch 1"):
        trainer.run_training(
            replace(resume_context.config, max_epochs=1),
            raw_paths=[tmp_path / "prepared.json"],
            validation_paths=[tmp_path / "val.json"],
            device_name="cpu",
            resume_path=checkpoint_path,
        )


@pytest.mark.parametrize("pps_enabled", (False, True))
def test_restore_best_state_uses_checkpoint_metadata_and_best_fallback(tmp_path, resume_context, pps_enabled):
    best_metrics = {
        **resume_context.checkpoint["metrics"],
        "top1_accuracy": 0.8,
        "top3_accuracy": 0.95,
    }
    if pps_enabled:
        best_metrics.update(val_pps=280.0, val_pps_normalized=0.7, top1_val_pps_average=0.75)
    best_key = (0.75 if pps_enabled else 0.8, 0.8, 0.95, -0.2)
    checkpoint = {
        **resume_context.checkpoint,
        "best_key": best_key,
        "best_val_metrics": best_metrics,
    }
    key, metrics = checkpoint_module._restore_best_state(
        checkpoint,
        tmp_path / "resume.pt",
        pps_enabled=pps_enabled,
    )
    assert key == best_key
    assert metrics == best_metrics

    resume_path = tmp_path / "resume.pt"
    best_path = tmp_path / "best.pt"
    write_pt(resume_path, resume_context.checkpoint)
    write_pt(best_path, {"metrics": best_metrics})
    key, metrics = checkpoint_module._restore_best_state(
        resume_context.checkpoint,
        resume_path,
        pps_enabled=pps_enabled,
    )
    assert key == best_key
    assert metrics == best_metrics


def test_resume_ignores_previous_ppg_scores_even_with_saved_best_key(tmp_path, resume_context):
    old_metrics = {**resume_context.checkpoint["metrics"], "val_ppg": 550.0, "top1_val_ppg_average": 0.625}
    checkpoint = {
        **resume_context.checkpoint,
        "metrics": old_metrics,
        "best_key": (0.625, 0.7, 0.9, -0.2),
        "best_val_metrics": old_metrics,
    }
    resume_path = tmp_path / "resume.pt"
    assert checkpoint_module._restore_best_state(checkpoint, resume_path, pps_enabled=True) == (None, {})
    write_pt(tmp_path / "best.pt", checkpoint)
    assert checkpoint_module._restore_best_state(
        {"metrics": old_metrics}, resume_path, pps_enabled=True,
    ) == (None, {})


def test_restore_scheduler_state_loads_saved_state():
    model = nn.Linear(1, 1)
    optimizer = build_adamw(model, learning_rate=0.01, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0 / (step + 1))
    optimizer.step()
    scheduler.step()
    saved_state = scheduler.state_dict()

    restored_model = nn.Linear(1, 1)
    restored_optimizer = build_adamw(restored_model, learning_rate=0.01, weight_decay=0.01)
    restored_scheduler = torch.optim.lr_scheduler.LambdaLR(
        restored_optimizer,
        lambda step: 1.0 / (step + 1),
    )
    checkpoint_module._restore_scheduler_state(
        restored_scheduler,
        {"scheduler_state_dict": saved_state},
        completed_steps=99,
    )

    assert restored_scheduler.state_dict() == saved_state


def test_restore_rng_state_restores_matching_cuda_state_and_rejects_count_mismatch(monkeypatch):
    cuda_states = [torch.tensor([1]), torch.tensor([2])]
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        torch.cuda,
        "set_rng_state_all",
        lambda state: calls.append(state),
    )

    checkpoint_module._restore_rng_state({"rng_state": {"cuda": cuda_states}})
    assert calls == [cuda_states]

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(ValueError, match="CUDA RNG state device count mismatch"):
        checkpoint_module._restore_rng_state({"rng_state": {"cuda": cuda_states}})
