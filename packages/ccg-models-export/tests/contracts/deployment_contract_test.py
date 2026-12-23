"""ONNX 部署契约与 manifest 校验测试。"""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch
from ccg_models_export import TENSOR_INPUT_NAMES, CapacityContract, DeploymentManifest
from ccg_models_export import export as export_module
from ccg_models_export.contracts.contract import make_inputs
from ccg_models_export.contracts.deployment_contract import (
    DEPLOYMENT_CONTRACT_VERSION,
    DEPLOYMENT_MANIFEST_VERSION,
    DeploymentContract,
)
from ccg_models_export.export.checkpoint import load_policy_contracts

from common.policy.config import ModelConfig
from common.policy.data.contracts.input_contract import (
    INPUT_CONTRACT_VERSION,
    TOKEN_ENCODING_CONTRACT,
)
from tests._onnx_export_fixtures import _write_small_checkpoint, _write_small_profile


@pytest.fixture(scope="module")
def manifest_schema():
    path = Path(export_module.__file__).parents[1] / "manifest.schema.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(("field", "value"), (
    ("history_tokens_per_action", 1),
    ("capacity_unit", "actions"),
    ("token_order", "scene, fused_pair_i, current_state"),
    ("token_order", "scene, (skill_i, state_i)*H, current_state"),
    ("effective_sequence_length", "scene_valid + history_valid + 1"),
    ("unsupported_capacity", 10),
))
def test_manifest_schema_strictly_rejects_fused_capacity_metadata(manifest_schema, field, value):
    jsonschema = pytest.importorskip("jsonschema")
    capacity_schema = manifest_schema["$defs"]["contract"]["properties"]["capacity"]
    validator = jsonschema.Draft202012Validator(capacity_schema)
    payload = CapacityContract(20).to_dict()
    validator.validate(payload)
    payload[field] = value
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(payload)


def test_manifest_schema_rejects_previous_deployment_version(manifest_schema):
    jsonschema = pytest.importorskip("jsonschema")
    version_schema = manifest_schema["$defs"]["contract"]["properties"]["contract_version"]
    validator = jsonschema.Draft202012Validator(version_schema)
    validator.validate(DEPLOYMENT_CONTRACT_VERSION)
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(DEPLOYMENT_CONTRACT_VERSION - 1)


def test_manifest_schema_and_loader_reject_previous_manifest_version(tmp_path, manifest_schema):
    jsonschema = pytest.importorskip("jsonschema")
    validator = jsonschema.Draft202012Validator(manifest_schema["properties"]["manifest_version"])
    validator.validate(DEPLOYMENT_MANIFEST_VERSION)
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(DEPLOYMENT_MANIFEST_VERSION - 1)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"manifest_version": DEPLOYMENT_MANIFEST_VERSION - 1}), encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="unsupported deployment manifest version"):
        DeploymentManifest.load(path, verify_files=False)


def test_manifest_schema_uses_authoritative_model_input_descriptor(manifest_schema):
    input_schema = manifest_schema["$defs"]["contract"]["properties"]["model_input_contract"]
    assert input_schema["properties"]["version"]["const"] == INPUT_CONTRACT_VERSION
    assert input_schema["properties"]["token_encoding"]["const"] == TOKEN_ENCODING_CONTRACT
    legacy = deepcopy(TOKEN_ENCODING_CONTRACT)
    legacy["context_encoding"]["state"] = "first_visible_ABS_then_raw_numeric_DELTA"
    jsonschema = pytest.importorskip("jsonschema")
    validator = jsonschema.Draft202012Validator(input_schema["properties"]["token_encoding"])
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(legacy)


@pytest.mark.parametrize("full_attention_residuals", [False, True])
def test_deployment_contract_preserves_actual_residual_path(tmp_path, manifest_schema, full_attention_residuals):
    jsonschema = pytest.importorskip("jsonschema")
    checkpoint, profile = tmp_path / "checkpoint.pt", tmp_path / "profile.json"
    _write_small_checkpoint(
        checkpoint, full_attention_residuals=full_attention_residuals,
        qk_norm_scale=1.7, logit_softcap=7.5,
    )
    _write_small_profile(profile)
    contracts = load_policy_contracts(checkpoint_path=checkpoint, deployment_profile_path=profile, precision="float32")
    payload = contracts.deployment_contract.to_dict()
    expected = "full_attention_residual" if full_attention_residuals else "hyper_connections"
    assert payload["residual_composition"]["type"] == expected
    assert payload["model_config"]["qk_norm_scale"] == 1.7
    assert payload["model_config"]["logit_softcap"] == 7.5
    assert payload["model_input_contract"]["token_encoding"]["attention_qk_normalization"] == (
        TOKEN_ENCODING_CONTRACT["attention_qk_normalization"]
    )
    assert payload["model_input_contract"]["token_encoding"]["output_projection"] == (
        TOKEN_ENCODING_CONTRACT["output_projection"]
    )
    assert payload["model_input_contract"]["token_encoding"]["logit_softcap"] == (
        TOKEN_ENCODING_CONTRACT["logit_softcap"]
    )
    restored = DeploymentContract.from_dict(payload)
    assert restored.to_dict() == payload
    validator = jsonschema.Draft202012Validator({"$ref": "#/$defs/contract", "$defs": manifest_schema["$defs"]})
    validator.validate(payload)
    wrong = deepcopy(payload)
    wrong["model_config"]["full_attention_residuals"] = not full_attention_residuals
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(wrong)
    with pytest.raises(ValueError, match="authoritative layouts"):
        DeploymentContract.from_dict(wrong)


def test_deployment_state_masks_use_base_width_and_outer_layout_cannot_override_saved_schema(tmp_path):
    checkpoint, profile = tmp_path / "checkpoint.pt", tmp_path / "profile.json"
    spec, _ = _write_small_checkpoint(checkpoint)
    _write_small_profile(profile)
    contract = load_policy_contracts(checkpoint_path=checkpoint, deployment_profile_path=profile,
                                     precision="float32").deployment_contract
    fields = {field.name: field for field in contract.tensor_inputs()}
    assert len(fields) == 14
    assert fields["current_state_vectors"].shape[-1] == spec.state_dim == 21
    assert fields["current_state_null_mask"].shape[-1] == spec.base_state_dim == 3
    assert fields["history_state_reset_mask"].shape[-1] == spec.base_state_dim
    assert "time-anchor ABS reset" in fields["history_state_reset_mask"].semantic
    assert "relative start/end and absolute duration" in fields["scene_vectors"].semantic
    assert fields["history_dead_positions"].shape == (1, contract.capacity.dead_capacity)
    assert fields["history_dead_mask"].dtype == "tensor(bool)"
    inputs = make_inputs(spec, contract.capacity, vocab_size=8, scene_valid=1, history_valid=1,
                         state_layout=contract.input_contract.schema.state_layout(spec.action_keys),
                         dtype=torch.float32, seed=19)
    contract.validate_tensor_inputs(inputs)
    named = dict(zip(TENSOR_INPUT_NAMES, inputs, strict=True))
    original_scene_mask = named["scene_mask"].clone()
    named["scene_mask"].fill_(True)
    with pytest.raises(ValueError, match="shared context_capacity"):
        contract.validate_tensor_inputs(inputs)
    named["scene_mask"].copy_(original_scene_mask)
    named["current_state_vectors"][0, spec.base_state_dim + 1:spec.base_state_dim + 3] = torch.tensor([.5, .25])
    contract.validate_tensor_inputs(inputs)
    named["current_state_vectors"][0, spec.base_state_dim] = .5
    with pytest.raises(ValueError, match="availability|binary"):
        contract.validate_tensor_inputs(inputs)
    payload = contract.to_dict()
    payload["state_layout"][0]["feature_keys"].reverse()
    with pytest.raises(ValueError, match="authoritative layouts"):
        DeploymentContract.from_dict(payload)


@pytest.mark.parametrize(("positions", "mask", "message"), (
    ((-1, 1), (True, True), "outside visible history"),
    ((0, 3), (True, True), "outside visible history"),
    ((2, 0), (True, True), "nondecreasing"),
    ((0, 1), (False, True), "right padding"),
))
def test_deployment_rejects_invalid_dead_event_boundaries(tmp_path, positions, mask, message):
    checkpoint, profile = tmp_path / "checkpoint.pt", tmp_path / "profile.json"
    spec, _ = _write_small_checkpoint(checkpoint)
    _write_small_profile(profile)
    contract = load_policy_contracts(checkpoint_path=checkpoint, deployment_profile_path=profile,
                                     precision="float32").deployment_contract
    inputs = make_inputs(spec, contract.capacity, vocab_size=8, scene_valid=1, history_valid=2,
                         state_layout=contract.input_contract.schema.state_layout(spec.action_keys),
                         dead_valid=2, dtype=torch.float32, seed=19)
    named = dict(zip(TENSOR_INPUT_NAMES, inputs, strict=True))
    # 同边界连续多个事件合法，mask=false 的补位数值不参与边界校验。
    named["history_dead_positions"][:, :2] = 2
    named["history_dead_positions"][:, 2:] = -99
    contract.validate_tensor_inputs(inputs)
    named["history_dead_positions"][:, :2] = torch.tensor(positions)
    named["history_dead_mask"][:, :2] = torch.tensor(mask)
    with pytest.raises(ValueError, match=message):
        contract.validate_tensor_inputs(inputs)


@pytest.mark.parametrize(("field", "value"), [
    (field, value)
    for field, values in (
        ("qk_norm_scale", [None, True, False, "1.2", 0, -1]),
        ("logit_softcap", [None, True, False, "15.0", 0, -1, 1e-46, 1e39]),
    )
    for value in values
])
def test_manifest_schema_rejects_missing_or_invalid_model_scale(manifest_schema, value, field):
    jsonschema = pytest.importorskip("jsonschema")
    validator = jsonschema.Draft202012Validator(manifest_schema["$defs"]["contract"]["properties"]["model_config"])
    payload = asdict(ModelConfig())
    validator.validate(payload)
    if value is None:
        payload.pop(field)
    else:
        payload[field] = value
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(payload)


@pytest.mark.parametrize(("field", "saved", "forged"), [
    ("qk_norm_scale", 1.7, 1.2),
    ("logit_softcap", 7.5, 15.0),
])
def test_deployment_model_scale_is_bound_by_saved_config_signature(tmp_path, field, saved, forged):
    checkpoint, profile = tmp_path / "checkpoint.pt", tmp_path / "profile.json"
    _write_small_checkpoint(checkpoint, **{field: saved})
    _write_small_profile(profile)
    contracts = load_policy_contracts(checkpoint_path=checkpoint, deployment_profile_path=profile, precision="float32")
    deployment = contracts.deployment_contract.to_dict()
    deployment["model_config"][field] = forged
    with pytest.raises(ValueError, match="authoritative layouts"):
        DeploymentContract.from_dict(deployment)


@pytest.mark.parametrize("cap", [torch.finfo(torch.float32).tiny, 1e-8, 2**-24, 2**-15, 65505.0, 65520.0, 1e10, 1e38])
def test_float16_export_rejects_softcap_outside_normal_output_range(tmp_path, manifest_schema, cap):
    """模型允许的 FP32 尺度不能绕过导出加载、部署对象或 manifest 的 FP16 限制。"""
    jsonschema = pytest.importorskip("jsonschema")

    checkpoint, profile = tmp_path / "checkpoint.pt", tmp_path / "profile.json"
    _write_small_checkpoint(checkpoint, logit_softcap=cap)
    _write_small_profile(profile)
    contracts = load_policy_contracts(checkpoint_path=checkpoint, deployment_profile_path=profile, precision="float32")
    saved = contracts.deployment_contract
    with pytest.raises(ValueError, match="float16.*logit_softcap.*FP16 normal range"):
        export_module.load_policy(checkpoint, precision="float16")
    with pytest.raises(ValueError, match="float16.*logit_softcap.*FP16 normal range"):
        DeploymentContract.create(
            precision="float16", capacity=saved.capacity, data_spec=saved.data_spec,
            input_contract=saved.input_contract, model_config=saved.model_config,
            repetition_config=saved.repetition_config, vocab_entries=saved.vocab_entries,
            capacity_report=contracts.capacity_report, embedding_vocab_size=contracts.vocab_size,
        )
    # 重新生成相符的签名和张量 dtype，仍必须由数值契约拒绝。
    payload = replace(saved, precision="float16").to_dict()
    with pytest.raises(ValueError, match="float16.*logit_softcap.*FP16 normal range"):
        DeploymentContract.from_dict(payload)
    validator = jsonschema.Draft202012Validator({"$defs": manifest_schema["$defs"], "$ref": "#/$defs/contract"})
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(payload)


@pytest.mark.parametrize("cap", [torch.finfo(torch.float16).tiny, 0.001, 15.0, torch.finfo(torch.float16).max])
def test_float16_softcap_normal_range_includes_both_endpoints(tmp_path, manifest_schema, cap):
    jsonschema = pytest.importorskip("jsonschema")

    checkpoint, profile = tmp_path / "checkpoint.pt", tmp_path / "profile.json"
    _write_small_checkpoint(checkpoint, logit_softcap=cap)
    _write_small_profile(profile)
    contracts = load_policy_contracts(checkpoint_path=checkpoint, deployment_profile_path=profile, precision="float16")
    assert contracts.dtype == torch.float16
    assert contracts.policy.model.config.logit_softcap == cap
    payload = contracts.deployment_contract.to_dict()
    assert DeploymentContract.from_dict(payload).model_config["logit_softcap"] == cap
    jsonschema.Draft202012Validator({"$defs": manifest_schema["$defs"], "$ref": "#/$defs/contract"}).validate(payload)


@pytest.mark.parametrize("precision", ["float32", "bf16"])
@pytest.mark.parametrize("cap", [torch.finfo(torch.float32).tiny, 1e-8, 65520.0, 1e38])
def test_other_deployment_precisions_keep_existing_softcap_range(tmp_path, manifest_schema, precision, cap):
    jsonschema = pytest.importorskip("jsonschema")

    checkpoint, profile = tmp_path / "checkpoint.pt", tmp_path / "profile.json"
    _write_small_checkpoint(checkpoint, logit_softcap=cap)
    _write_small_profile(profile)
    contracts = load_policy_contracts(checkpoint_path=checkpoint, deployment_profile_path=profile, precision=precision)
    payload = contracts.deployment_contract.to_dict()
    assert DeploymentContract.from_dict(payload).model_config["logit_softcap"] == cap
    jsonschema.Draft202012Validator({"$defs": manifest_schema["$defs"], "$ref": "#/$defs/contract"}).validate(payload)


def test_deployment_rejects_reassigned_vocab_rows_even_with_recomputed_signatures(tmp_path):
    checkpoint, profile = tmp_path / "checkpoint.pt", tmp_path / "profile.json"
    _write_small_checkpoint(checkpoint)
    _write_small_profile(profile)
    contracts = load_policy_contracts(checkpoint_path=checkpoint, deployment_profile_path=profile, precision="float32")
    entries = list(contracts.deployment_contract.vocab_entries)
    entries[0], entries[1] = (entries[0][0], entries[1][1]), (entries[1][0], entries[0][1])
    wrong = replace(contracts.deployment_contract, vocab_entries=tuple(entries))
    with pytest.raises(ValueError, match="deployment skill vocab mismatch"):
        wrong.validate(embedding_vocab_size=8)
    # 签名与内容一致也不能把错误映射变成 checkpoint 的权威词表。
    with pytest.raises(ValueError, match="deployment skill vocab mismatch"):
        DeploymentContract.from_dict(wrong.to_dict())
