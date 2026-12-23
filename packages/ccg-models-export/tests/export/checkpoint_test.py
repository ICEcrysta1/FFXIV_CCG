"""导出时的 checkpoint 加载与模型契约恢复测试。"""

from __future__ import annotations

import json

import pytest
import torch
from ccg_models_export import export as export_module
from ccg_models_export.contracts.deployment_contract import DeploymentContract
from ccg_models_export.export.checkpoint import load_policy_contracts

from common.policy.data.contracts.input_contract import INPUT_CONTRACT_VERSION
from common.pytorch.serialization import safe_torch_load
from tests._onnx_export_fixtures import _write_small_checkpoint, _write_small_profile


def test_export_uses_checkpoint_vocab_instead_of_stale_profile(tmp_path):
    checkpoint, profile = tmp_path / "checkpoint.pt", tmp_path / "profile.json"
    _, saved = _write_small_checkpoint(checkpoint)
    _write_small_profile(profile)
    payload = json.loads(profile.read_text(encoding="utf-8"))
    entries = payload["vocab_entries"]
    entries[0]["vocab_id"], entries[1]["vocab_id"] = entries[1]["vocab_id"], entries[0]["vocab_id"]
    profile.write_text(json.dumps(payload), encoding="utf-8", newline="\n")
    contracts = load_policy_contracts(checkpoint_path=checkpoint, deployment_profile_path=profile, precision="float32")
    assert contracts.deployment_contract.vocab_entries == saved.skill_vocab_entries
    assert contracts.contract_payload["vocab"] == saved.create_skill_vocab().to_dict()
    assert contracts.capacity_report["vocab_entries"] == saved.create_skill_vocab().to_dict()["entries"]


@pytest.mark.parametrize(("context_capacity", "history_reset_keep"), ((11, 4), (12, 5)))
def test_export_rejects_scene_without_room_for_saved_history_reset(tmp_path, context_capacity, history_reset_keep):
    checkpoint, profile = tmp_path / "checkpoint.pt", tmp_path / "profile.json"
    _write_small_checkpoint(checkpoint)
    _write_small_profile(profile)
    payload = safe_torch_load(checkpoint)
    payload["model_config"].update(context_capacity=context_capacity, history_reset_keep=history_reset_keep)
    torch.save(payload, checkpoint)

    # 场景和当前状态单独放得下，但不足以执行 checkpoint 要求的历史重置。
    with pytest.raises(ValueError, match="history_reset_keep"):
        load_policy_contracts(checkpoint_path=checkpoint, deployment_profile_path=profile, precision="float32")


@pytest.mark.parametrize(("context_capacity", "history_reset_keep"), ((12, 4), (8, 2)))
def test_export_accepts_exact_scene_and_saved_history_reset_budget(tmp_path, context_capacity, history_reset_keep):
    from common.policy.data.encoding.history_window import history_window_length

    checkpoint, profile = tmp_path / "checkpoint.pt", tmp_path / "profile.json"
    _write_small_checkpoint(checkpoint)
    _write_small_profile(profile)
    payload = safe_torch_load(checkpoint)
    payload["model_config"].update(context_capacity=context_capacity, history_reset_keep=history_reset_keep)
    torch.save(payload, checkpoint)

    contracts = load_policy_contracts(checkpoint_path=checkpoint, deployment_profile_path=profile, precision="float32")
    saved_config = contracts.policy.model.config
    assert saved_config.context_capacity == context_capacity
    assert saved_config.history_reset_keep == history_reset_keep
    # 让历史真正溢出一次，确认刚好够用的配置能保留要求的完整历史。
    total_history = history_reset_keep + 1
    assert history_window_length(
        total_history, saved_config.context_capacity, saved_config.history_reset_keep,
        request_times=range(total_history), scene_end_times=(1000.0,) * 3,
        current_request_time=float(total_history),
    ) == history_reset_keep


@pytest.mark.parametrize("full_attention_residuals", [False, True])
def test_load_policy_preserves_saved_readout_and_qk_scale_without_project_yaml(tmp_path, monkeypatch, full_attention_residuals):
    import common.game.config as config_module

    checkpoint = tmp_path / "checkpoint.pt"
    _write_small_checkpoint(
        checkpoint, full_attention_residuals=full_attention_residuals,
        qk_norm_scale=1.7, logit_softcap=7.5,
    )
    monkeypatch.setattr(
        config_module, "load_project_config",
        lambda **_kwargs: pytest.fail("checkpoint readout and QK scales must not load project YAML"),
    )
    policy, _, _, _, payload = export_module.load_policy(checkpoint, precision="float32")
    assert policy.model.config.qk_norm_scale == 1.7
    assert all(layer.qk_norm_scale == 1.7 for layer in policy.model.encoder.layers)
    assert policy.model.config.logit_softcap == 7.5
    assert policy.model.output_head.bias is None
    assert policy.model.output_head.weight.shape == (3, 16)
    saved_head = payload["model_state_dict"]["output_head.weight"]
    saved_embedding = payload["model_state_dict"]["input_encoder.skill_embed.weight"]
    assert not torch.equal(saved_head, saved_embedding[list(policy.model.data_spec.action_to_vocab_id)])
    assert hasattr(policy.model.encoder, "residual_mix") is (not full_attention_residuals)
    for name, tensor in policy.model.state_dict().items():
        torch.testing.assert_close(tensor, payload["model_state_dict"][name], atol=0, rtol=0)


@pytest.mark.parametrize("field", ["qk_norm_scale", "logit_softcap"])
@pytest.mark.parametrize("value", ["missing", 0])
def test_checkpoint_and_deployment_reject_missing_or_invalid_model_scale(tmp_path, field, value):
    # 缺失元数据独立于默认值；错误数值也不能靠重算部署签名绕过模型校验。
    checkpoint, profile = tmp_path / "checkpoint.pt", tmp_path / "profile.json"
    _write_small_checkpoint(checkpoint)
    _write_small_profile(profile)
    contracts = load_policy_contracts(checkpoint_path=checkpoint, deployment_profile_path=profile, precision="float32")
    deployment = contracts.deployment_contract.to_dict()
    payload = safe_torch_load(checkpoint)
    for model_config in (payload["model_config"], deployment["model_config"]):
        if value == "missing":
            model_config.pop(field)
        else:
            model_config[field] = value
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match=field):
        export_module.load_policy(checkpoint, precision="float32")
    with pytest.raises(ValueError, match=field):
        DeploymentContract.from_dict(deployment)


@pytest.mark.parametrize("legacy", ["version", "shared_projection", "missing_softcap", "wrong_softcap_dtype"])
def test_load_policy_rejects_previous_shared_or_uncapped_output(tmp_path, legacy):
    checkpoint = tmp_path / "checkpoint.pt"
    _write_small_checkpoint(checkpoint)
    payload = safe_torch_load(checkpoint)
    encoding = payload["input_contract"]["token_encoding"]
    if legacy == "version":
        payload["input_contract"]["version"] = 19
    elif legacy == "shared_projection":
        encoding["output_projection"] = "hidden @ E[action_to_vocab_id].T"
    elif legacy == "missing_softcap":
        encoding.pop("logit_softcap")
    else:
        encoding["logit_softcap"]["compute_dtype"] = "bfloat16"
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="input contract version|token_encoding"):
        export_module.load_policy(checkpoint, precision="float32")


@pytest.mark.parametrize("legacy", ["version", "missing_descriptor", "wrong_descriptor"])
def test_load_policy_rejects_unnormalized_qk_checkpoint(tmp_path, legacy):
    checkpoint = tmp_path / "checkpoint.pt"
    _write_small_checkpoint(checkpoint)
    payload = safe_torch_load(checkpoint)
    if legacy == "version":
        payload["input_contract"]["version"] = 18
    elif legacy == "missing_descriptor":
        payload["input_contract"]["token_encoding"].pop("attention_qk_normalization")
    else:
        payload["input_contract"]["token_encoding"]["attention_qk_normalization"]["eps"] = 1e-5
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="input contract version|token_encoding"):
        export_module.load_policy(checkpoint, precision="float32")


@pytest.mark.parametrize("field", ["hc_mult", "hc_sinkhorn_iters", "hc_eps", "swiglu_limit"])
def test_load_policy_requires_all_saved_hyper_connection_and_swiglu_fields(tmp_path, field):
    checkpoint = tmp_path / "checkpoint.pt"
    _write_small_checkpoint(checkpoint)
    payload = safe_torch_load(checkpoint)
    payload["model_config"].pop(field)
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match=field):
        export_module.load_policy(checkpoint, precision="float32")


def test_load_policy_rejects_experiment_guard_even_with_current_contract(tmp_path):
    checkpoint = tmp_path / "checkpoint.pt"
    _write_small_checkpoint(checkpoint)
    payload = safe_torch_load(checkpoint)
    payload["model_state_dict"]["_learned_residual_mix_experiment_guard"] = torch.tensor(1)
    torch.save(payload, checkpoint)
    with pytest.raises(RuntimeError, match="Unexpected key.*_learned_residual_mix_experiment_guard"):
        export_module.load_policy(checkpoint, precision="float32")


def test_load_policy_rejects_removed_candidate_shared_semantics(tmp_path):
    checkpoint = tmp_path / "checkpoint.pt"
    _write_small_checkpoint(checkpoint)
    payload = safe_torch_load(checkpoint)
    payload["model_config"] = dict(payload["model_config"])
    payload["model_config"]["position_id_semantics"] = "candidate_block_shared"
    torch.save(payload, checkpoint)

    with pytest.raises(ValueError, match="removed model options"):
        export_module.load_policy(checkpoint, precision="float32")


def test_load_policy_rejects_stage1_fusion_config_and_input_contract(tmp_path):
    checkpoint = tmp_path / "checkpoint.pt"
    _write_small_checkpoint(checkpoint)
    payload = safe_torch_load(checkpoint)
    payload["model_config"]["pair_embedding_dim"] = 8
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="pair_embedding_dim is removed"):
        export_module.load_policy(checkpoint, precision="float32")
    payload["model_config"].pop("pair_embedding_dim")
    payload["input_contract"]["version"] = 10
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="input contract version"):
        export_module.load_policy(checkpoint, precision="float32")
    payload["input_contract"]["version"] = INPUT_CONTRACT_VERSION
    payload["input_contract"].pop("token_encoding")
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="token_encoding"):
        export_module.load_policy(checkpoint, precision="float32")


@pytest.mark.parametrize("activation", ("gelu", "swiglu"))
def test_load_policy_preserves_ffn_weights_and_rejects_mislabeled_activation(tmp_path, activation):
    checkpoint = tmp_path / "checkpoint.pt"
    _write_small_checkpoint(checkpoint, activation=activation)
    policy, _, _, _, payload = export_module.load_policy(checkpoint, precision="float32")
    assert policy.model.config.transformer_activation == activation
    for name, tensor in policy.model.state_dict().items():
        torch.testing.assert_close(tensor, payload["model_state_dict"][name], atol=0, rtol=0)

    payload = dict(payload)
    payload["model_config"] = dict(payload["model_config"])
    payload["model_config"]["transformer_activation"] = (
        "gelu" if activation == "swiglu" else "swiglu"
    )
    mislabeled = tmp_path / "mislabeled.pt"
    torch.save(payload, mislabeled)
    with pytest.raises(RuntimeError, match=r"Error\(s\) in loading state_dict"):
        export_module.load_policy(mislabeled, precision="float32")
