"""因果策略模型、注意力与独立动作输出头。"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict

import pytest
from ccg_contracts.data_spec import DataSpec
from ccg_contracts.optimizer import OptimizerConfig
from ccg_contracts.policy import ModelConfig
from ccg_contracts.repetition import (
    RepetitionConfig,
)
from ccg_contracts.skill_vocab import SkillVocab
from ccg_data.collator import TrainingCollator
from ccg_fixtures.model import (
    attach_rope,
    make_batch,
    make_checkpoint,
    make_data_spec,
    make_encoder_spec,
)
from ccg_fixtures.training_cache import make_dataset as _make_dataset
from ccg_fixtures.training_cache import make_demo_pt as _make_demo_pt
from ccg_kernels.adamw.optimizer import build_adamw
from ccg_kernels.attention.attention_masks import build_causal_attention_mask
from ccg_kernels.causal.trace import trace_encoder
from ccg_kernels.losses.primary import primary_loss
from ccg_kernels.master_weights.optimizer import FP32MasterOptimizer
from ccg_kernels.mtp.prediction import MultiTokenPrediction
from ccg_kernels.preln.transformer import TraceableTransformerEncoderLayer
from ccg_kernels.pytorch.backend import F, nn, torch
from ccg_kernels.pytorch.execution import autocast_context, move_batch
from ccg_kernels.pytorch.precision import model_dtype
from ccg_models.checkpoint import ModelCheckpoint
from ccg_models.model import CausalPolicyModel
from ccg_models.precision import set_parameter_dtype
from ccg_models.repetition import apply_repetition_penalty
from ccg_training.optimizer import build_optimizer


@pytest.mark.parametrize("num_kv_heads,full_attention_residuals,scale", [
    (4, False, 1.2), (2, False, 1.2), (1, False, 1.2), (1, True, 0.7),
])
def test_qk_head_rmsnorm_follows_rope_and_matches_trace_attention(
    monkeypatch, num_kv_heads, full_attention_residuals, scale,
):
    """用实际 attention 边界与独立公式验证 head 范数、位置和 trace 权重。"""
    from ccg_kernels.causal import encoder as causal_encoder

    torch.manual_seed(820)
    spec = make_data_spec()
    model = CausalPolicyModel(
        spec, ModelConfig(
            d_model=32, n_layers=2, n_heads=4, num_kv_heads=num_kv_heads,
            ff_dim=48, dropout=0.0, transformer_activation="swiglu",
            full_attention_residuals=full_attention_residuals, qk_norm_scale=scale,
        ), vocab_size=3,
    ).eval()
    batch = make_batch(spec, batch_size=2, history_length=2, scene_length=2,
                       dtype=torch.float32)
    batch["scene_mask"][1, -1] = False
    batch["history_mask"][1, -1] = False
    rotated, attention_calls = [], []
    original_attention = causal_encoder.run_head_attention

    def perturb_rope_output(_module, _args, output):
        # 正常 RoPE 与 RMS 在数学上可交换；非均匀 hook 才能锁定真实先后顺序。
        query, key = output
        channels = torch.arange(1, query.shape[-1] + 1, dtype=query.dtype)
        changed = (query * channels, key * channels.flip(0))
        rotated.append(tuple(value.detach().clone() for value in changed))
        return changed

    def observe_attention(layer, query, key, value, **kwargs):
        raw_query, raw_key = rotated[-1]
        epsilon = torch.finfo(raw_query.dtype).eps
        expected = tuple(
            tensor * scale / (tensor.square().mean(-1, keepdim=True) + epsilon).sqrt()
            for tensor in (raw_query, raw_key)
        )
        torch.testing.assert_close(query, expected[0], rtol=2e-6, atol=2e-6)
        torch.testing.assert_close(key, expected[1], rtol=2e-6, atol=2e-6)
        assert query.shape[1] == 4
        assert key.shape[1] == value.shape[1] == num_kv_heads
        for tensor in (query, key):
            head_rms = tensor.square().mean(-1).sqrt()
            torch.testing.assert_close(head_rms, torch.full_like(head_rms, scale),
                                       rtol=2e-6, atol=2e-6)
        output, weights = original_attention(layer, query, key, value, **kwargs)
        if kwargs["collect_attention"]:
            # 独立展开 MQA/GQA，按合法 key 与严格因果 mask 计算完整逐 head 权重。
            expanded_key = key.repeat_interleave(4 // num_kv_heads, dim=1)
            scores = query @ expanded_key.transpose(-2, -1) / query.shape[-1] ** 0.5
            count = query.shape[2]
            causal = torch.arange(count).view(-1, 1) >= torch.arange(count).view(1, -1)
            allowed = kwargs["key_valid"][:, None, None, :] & causal
            expected_weights = scores.masked_fill(~allowed, -torch.inf).softmax(-1)
            torch.testing.assert_close(weights, expected_weights, rtol=2e-6, atol=2e-6)
        attention_calls.append(kwargs["collect_attention"])
        return output, weights

    monkeypatch.setattr(causal_encoder, "run_head_attention", observe_attention)
    handle = model.encoder.rotary_position_encoding.register_forward_hook(perturb_rope_output)
    try:
        with torch.no_grad():
            logits = model(batch)["logits"]
            trace = model.trace(batch)
            traced_logits = model.score_hidden(trace.encoded, trace.hidden, batch)
            hidden_trace = model.trace(batch, collect_attention=False)
    finally:
        handle.remove()
    assert attention_calls == [False, False, True, True, False, False]
    assert len(trace.attentions) == len(hidden_trace.layer_hidden) == model.config.n_layers
    assert hidden_trace.attentions == ()
    assert trace.encoded.keys() - hidden_trace.encoded.keys() == {"attention_mask"}
    assert hidden_trace.encoded["current_state_position"] == trace.encoded["current_state_position"]
    for actual, expected in zip(hidden_trace.layer_hidden, trace.layer_hidden, strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(hidden_trace.hidden, trace.hidden, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(model.score_hidden(hidden_trace.encoded, hidden_trace.hidden, batch),
                               logits, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(logits, traced_logits, rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize("num_kv_heads,full_attention_residuals,attention_block", [
    (4, False, False), (2, False, True), (1, True, False), (1, True, True),
])
def test_qk_normalization_preserves_recomputed_forward_and_gradients(
    num_kv_heads, full_attention_residuals, attention_block,
):
    """非默认 Q/K 尺度下，SDPA/整块/Full AttnRes 重算保留输入和所有参数梯度。"""
    from ccg_kernels.causal.encoder import run_causal_encoder

    torch.manual_seed(821)
    spec = make_data_spec()
    config = ModelConfig(
        d_model=16, n_layers=2, n_heads=4, num_kv_heads=num_kv_heads,
        ff_dim=32, dropout=0.1, transformer_activation="swiglu",
        full_attention_residuals=full_attention_residuals, qk_norm_scale=0.85,
    )
    eager = CausalPolicyModel(spec, config, vocab_size=3).float().train()
    recomputed = CausalPolicyModel(spec, config, vocab_size=3).float().train()
    recomputed.load_state_dict(eager.state_dict())
    recomputed.enable_activation_checkpoint_attention(True, block=attention_block)
    recomputed.enable_activation_checkpoint_ffn(True)
    template = torch.randn(2, 5, 16, dtype=torch.float32)
    target = torch.randn_like(template)
    valid = torch.tensor([[True, True, True, True, True],
                          [True, True, False, True, True]])
    positions = torch.tensor([[0, 1, 2, 3, 4], [0, 1, 0, 2, 3]])

    def run(model):
        tokens = template.detach().clone().requires_grad_(True)
        # 相同 dropout 起点，同时覆盖会消费 RNG 的层内和外层重算。
        torch.manual_seed(822)
        hidden = run_causal_encoder(model.encoder, {
            "tokens": tokens, "valid": valid, "position_ids": positions,
        }).hidden
        (hidden * target).sum().backward()
        gradients = {name: parameter.grad.detach().clone()
                     for name, parameter in model.encoder.named_parameters()
                     if parameter.grad is not None}
        return hidden.detach(), tokens.grad.detach(), gradients

    expected, expected_input_grad, expected_grads = run(eager)
    actual, actual_input_grad, actual_grads = run(recomputed)
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(actual_input_grad, expected_input_grad, rtol=2e-6, atol=2e-6)
    assert actual_grads.keys() == expected_grads.keys()
    for name, gradient in actual_grads.items():
        assert torch.isfinite(gradient).all()
        torch.testing.assert_close(gradient, expected_grads[name], rtol=2e-6, atol=2e-6)
    # 标准 MHA 使用 packed 投影，GQA/MQA 使用独立投影；两种布局都要保留 Q/K 梯度。
    if num_kv_heads == 4:
        for gradient in actual_grads["layers.0.self_attn.in_proj_weight"].chunk(3, dim=0)[:2]:
            assert torch.count_nonzero(gradient) > 0
    else:
        for name in ("q_proj", "k_proj"):
            assert torch.count_nonzero(actual_grads[f"layers.0.self_attn.{name}.weight"]) > 0


def test_future_current_state_cannot_change_earlier_context_hidden():
    torch.manual_seed(73)
    spec = make_data_spec()
    model = CausalPolicyModel(
        spec,
        ModelConfig(d_model=16, n_layers=2,
                    n_heads=4, ff_dim=32, dropout=0.0),
        vocab_size=3,
    ).eval()
    batch = make_batch(spec)
    first = model.trace(batch)
    altered = dict(batch, current_state_vectors=batch["current_state_vectors"] + 7.0)
    second = model.trace(altered)
    current = first.encoded["current_state_position"]
    torch.testing.assert_close(first.hidden[:, :current], second.hidden[:, :current])
    assert not torch.allclose(first.hidden[:, current], second.hidden[:, current])


def test_action_supervision_metadata_does_not_enter_transformer():
    torch.manual_seed(74)
    spec = make_data_spec()
    model = CausalPolicyModel(
        spec,
        ModelConfig(d_model=16, n_layers=1,
                    n_heads=4, ff_dim=32, dropout=0.0),
        vocab_size=3,
    ).eval()
    batch = make_batch(spec)
    other = dict(batch, action_legal_mask=~batch["action_legal_mask"],
                 action_values=torch.tensor([[100.0, -100.0]]))
    with torch.no_grad():
        torch.testing.assert_close(model(batch)["logits"], model(other)["logits"])
    assert model.input_encoder(batch)["tokens"].shape[1] == 6


@torch.no_grad()
def test_eval_mtp_requires_targets_and_preserves_main_logits_with_kv_cache():
    spec = make_data_spec()
    config = ModelConfig(d_model=16, n_layers=1, n_heads=2, ff_dim=32, dropout=0.0)
    model = CausalPolicyModel(spec, config, vocab_size=3)
    model.mtp = MultiTokenPrediction(config, depth=2)
    model.eval()
    batch = make_batch(spec)
    labeled = dict(batch, mtp_targets=torch.tensor([[1, -100]]))
    baseline = model(batch)
    assert "mtp_logits" not in baseline
    model.enable_kv_cache()
    validation = model(labeled)
    assert validation["mtp_logits"].shape == (1, 2, spec.num_actions)
    torch.testing.assert_close(validation["logits"], baseline["logits"])
    replay = model(batch)
    assert "mtp_logits" not in replay
    torch.testing.assert_close(replay["logits"], baseline["logits"])


def test_common_model_uses_pt_dimensions_and_job_route(tmp_path):
    pt_path = _make_demo_pt(tmp_path, ["fire_iii", "fire_iv"], fight_id="model_demo")
    dataset = _make_dataset([pt_path])
    data_spec = DataSpec.from_dataset(dataset)

    model = CausalPolicyModel(
        data_spec,
        ModelConfig(d_model=32, n_layers=1, n_heads=4, ff_dim=64, dropout=0.0),
        vocab_size=SkillVocab.build_from_job_tag(data_spec.job_tag).size(),
    ).eval()
    batch = TrainingCollator()([dataset[0], dataset[1]])
    from ccg_data.encoding.context_encoding import ContextEncoder

    batch = ContextEncoder(dataset.normalizer, dataset.schema, layout=dataset.state_layout).encode(batch)

    output = model(batch)
    assert data_spec.job_tag == "black_mage"
    assert output["logits"].shape == (2, data_spec.num_actions)
    assert output["top3_accuracy"].ndim == 0

    inference_batch = {key: value for key, value in batch.items() if key != "label_index"}
    predictions, logits = model.predict(inference_batch)
    assert predictions.shape == (2,)
    assert logits.shape == (2, data_spec.num_actions)


@pytest.mark.parametrize("precision", ("float32", "bf16"))
def test_swiglu_training_updates_all_ffn_projections_with_checkpointing(tmp_path, precision):
    if precision == "bf16" and (
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()
    ):
        pytest.skip("CUDA BF16 is unavailable")
    device = torch.device("cuda" if precision == "bf16" else "cpu")
    if device.type == "cuda":
        torch._dynamo.reset()
    torch.manual_seed(53)
    pt_path = _make_demo_pt(tmp_path, ["fire_iii", "fire_iv"], fight_id="swiglu_train")
    dataset = _make_dataset([pt_path])
    data_spec = DataSpec.from_dataset(dataset)
    model = CausalPolicyModel(
        data_spec,
        ModelConfig(
            d_model=32, n_layers=2, n_heads=4, num_kv_heads=1,
            ff_dim=96, dropout=0.1, transformer_activation="swiglu",
        ),
        vocab_size=SkillVocab.build_from_job_tag(data_spec.job_tag).size(),
    ).to(device=device).train()
    dtype = model_dtype(precision)
    set_parameter_dtype(model, dtype)
    assert all(p.dtype == torch.float32 for p in model.encoder.residual_mix.parameters())
    assert all(p.dtype == dtype for p in model.encoder.layers.parameters())
    assert model.output_head.weight.dtype == dtype
    model.enable_activation_checkpoint_attention()
    model.enable_activation_checkpoint_ffn()
    batch = move_batch(TrainingCollator()([dataset[0], dataset[1]]), device)
    from ccg_data.encoding.context_encoding import ContextEncoder

    batch = ContextEncoder(dataset.normalizer, dataset.schema, layout=dataset.state_layout).to(device=device).encode(batch)
    optimizer = build_adamw(model, learning_rate=0.01, weight_decay=0.01)
    weights_before = {
        (index, name): getattr(layer, name).weight.detach().clone()
        for index, layer in enumerate(model.encoder.layers)
        for name in ("linear1", "gate_proj", "linear2")
    }
    with autocast_context(device, precision):
        loss = primary_loss(model(batch), batch)
    assert torch.isfinite(loss)
    loss.backward()
    for layer in model.encoder.layers:
        for name in ("linear1", "gate_proj", "linear2"):
            gradient = getattr(layer, name).weight.grad
            assert gradient is not None
            assert torch.isfinite(gradient).all()
            assert torch.count_nonzero(gradient) > 0
    optimizer.step()
    for (index, name), before in weights_before.items():
        after = getattr(model.encoder.layers[index], name).weight
        assert torch.isfinite(after).all()
        assert not torch.equal(before, after)


def test_rope_logits_are_invariant_to_other_samples_right_padding():
    data_spec = make_data_spec(
        base_state_dim=3, scene_dim=2, skill_feature_dim=1,
        action_keys=("fire_iii", "fire_iv"),
        skill_feature_names=("potency",),
    )
    model = CausalPolicyModel(
        data_spec,
        ModelConfig(
            d_model=8,
            n_layers=1,
            n_heads=2,
            ff_dim=16,
            dropout=0.0,
        ),
        vocab_size=4,
    ).eval()

    short_batch = {
        "history_skill_ids": torch.tensor([[1]]),
        "history_skill_features": torch.tensor([[[0.25]]]),
        "history_state_vectors": torch.nn.functional.pad(torch.tensor([[[0.1, 0.2, 0.3]]]), (0, 12)),
        "history_state_null_mask": torch.zeros((1, 1, 3), dtype=torch.bool),
        "history_dead_positions": torch.empty((1, 0), dtype=torch.long),
        "history_dead_mask": torch.zeros((1, 0), dtype=torch.bool),
        "history_mask": torch.ones((1, 1), dtype=torch.bool),
        'current_state_vectors': torch.nn.functional.pad((torch.tensor(
            [[[0.2, 0.3, 0.4], [0.5, 0.6, 0.7]]]
        ))[:, 0, :], (0, 12)),
        'current_state_null_mask': (torch.zeros((1, 2, 3), dtype=torch.bool))[:, 0, :],
        "action_legal_mask": torch.ones((1, 2), dtype=torch.bool),
        "scene_vectors": torch.tensor([[[0.1, 0.2], [0.3, 0.4]]]),
        "scene_types": torch.zeros((1, 2), dtype=torch.long),
        "scene_mask": torch.ones((1, 2), dtype=torch.bool),
        "history_state_reset_mask": torch.zeros_like(torch.tensor([[[0.1, 0.2, 0.3]]]), dtype=torch.bool),
        "current_state_reset_mask": torch.zeros_like((torch.tensor(
            [[[0.2, 0.3, 0.4], [0.5, 0.6, 0.7]]]
        ))[:, 0, :], dtype=torch.bool),
    }
    padded_batch = {
        key: torch.cat((value, value), dim=0)
        for key, value in short_batch.items()
    }
    padded_batch["scene_vectors"] = torch.cat(
        (
            torch.cat((short_batch["scene_vectors"], torch.zeros((1, 1, 2))), dim=1),
            torch.tensor([[[0.7, 0.8], [0.9, 1.0], [1.1, 1.2]]]),
        ),
        dim=0,
    )
    padded_batch["scene_types"] = torch.zeros((2, 3), dtype=torch.long)
    padded_batch["scene_mask"] = torch.tensor(
        [[True, True, False], [True, True, True]]
    )
    padded_batch["history_skill_ids"] = torch.tensor([[1, 0], [2, 3]])
    padded_batch["history_skill_features"] = torch.tensor(
        [[[0.25], [0.0]], [[0.6], [0.7]]]
    )
    padded_batch["history_state_vectors"] = torch.nn.functional.pad(torch.tensor(
        [
            [[0.1, 0.2, 0.3], [0.0, 0.0, 0.0]],
            [[0.8, 0.9, 1.0], [1.1, 1.2, 1.3]],
        ]
    ), (0, 12))
    padded_batch["history_state_null_mask"] = torch.tensor(
        [
            [[False, False, False], [True, True, True]],
            [[False, False, False], [False, False, False]],
        ]
    )
    padded_batch["history_mask"] = torch.tensor(
        [[True, False], [True, True]]
    )
    padded_batch["history_state_reset_mask"] = torch.zeros_like(
        padded_batch["history_state_vectors"][..., :data_spec.base_state_dim], dtype=torch.bool,
    )

    with torch.no_grad():
        standalone_logits = model(short_batch)["logits"]
        mixed_logits = model(padded_batch)["logits"]

    torch.testing.assert_close(
        standalone_logits[0], mixed_logits[0], rtol=1e-5, atol=1e-6
    )


def test_causal_attention_mask_allows_only_current_and_earlier_tokens():
    mask = build_causal_attention_mask(token_count=6, device=torch.device("cpu"))
    assert mask.shape == (6, 6)
    torch.testing.assert_close(mask, torch.ones((6, 6), dtype=torch.bool).triu(1))
    assert not mask[-1].any()


def test_model_encode_with_attention_returns_per_head_weights():
    data_spec = make_data_spec(
        base_state_dim=3, scene_dim=2, skill_feature_dim=1,
        action_keys=("fire_iii", "fire_iv"),
        skill_feature_names=("cast_time.seconds",),
    )
    model = CausalPolicyModel(
        data_spec,
        ModelConfig(
            d_model=8,
            n_layers=2,
            n_heads=2,
            ff_dim=16,
            dropout=0.0,
        ),
        vocab_size=4,
    ).eval()
    batch = make_batch(data_spec, history_length=1, scene_length=1)
    batch["history_state_reset_mask"] = torch.zeros_like(batch["history_state_reset_mask"])
    batch.pop("label_index")

    encoded, hidden, attentions = model.encode_with_attention(batch)

    assert hidden.shape == encoded["tokens"].shape
    assert len(attentions) == 2
    assert attentions[0].shape == (1, 2, encoded["tokens"].shape[1], encoded["tokens"].shape[1])
    assert encoded["current_state_position"] == 3
    assert encoded["tokens"].shape[1] == 4


def _model(*, actions=(3, 1, 4), softcap=15.0, dtype=torch.float32, repetition=None):
    spec = make_data_spec(num_actions=len(actions), action_to_vocab_id=actions,
                          action_keys=tuple(f"action_{index}" for index in range(len(actions))),
                          action_is_gcd=(True,) * len(actions))
    config = ModelConfig(d_model=8, n_layers=2, n_heads=2, num_kv_heads=1, ff_dim=16,
                         dropout=0.0, transformer_activation="swiglu", logit_softcap=softcap)
    return CausalPolicyModel(spec, config, vocab_size=6, repetition=repetition).to(dtype=dtype)


@pytest.mark.parametrize("default_dtype", (torch.float32, torch.float64, torch.bfloat16))
@pytest.mark.parametrize("device", (
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")),
))
def test_output_head_copies_action_row_order_without_extra_rng_or_shared_changes(monkeypatch, default_dtype, device):
    models, states, before_head_states = [], [], []

    def rng_states():
        return (torch.get_rng_state().clone(), *(
            [torch.cuda.get_rng_state().clone()] if device == "cuda" else []
        ))

    initialize_weights = CausalPolicyModel._init_weights

    def initialize_before_output_head(self):
        initialize_weights(self)
        before_head_states.append(rng_states())

    monkeypatch.setattr(CausalPolicyModel, "_init_weights", initialize_before_output_head)
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(default_dtype)
        with torch.device(device):
            for actions in ((3, 1, 4), (5, 2, 1)):
                torch.manual_seed(317)
                model = _model(actions=actions, dtype=default_dtype)
                models.append(model)
                states.append(rng_states())
                assert isinstance(model.output_head, torch.nn.Linear)
                assert model.output_head.bias is None
                assert model.output_head.weight.shape == (len(actions), model.config.d_model)
                for projection in (model.output_head, model.input_encoder.state_reset_proj):
                    assert projection.weight.device.type == device
                    assert projection.weight.dtype == default_dtype
                assert torch.count_nonzero(model.input_encoder.state_reset_proj.weight) == 0
                selected = model.input_encoder.skill_embed.weight[torch.tensor(actions)]
                torch.testing.assert_close(model.output_head.weight, selected, atol=0, rtol=0)
    finally:
        torch.set_default_dtype(previous_dtype)
    # 固定动作数以保留相同的状态输入维度，只调整动作行映射。
    assert all(torch.equal(left, right) for left, right in zip(states[0], states[1], strict=True))
    for before, after in zip(before_head_states, states, strict=True):
        assert all(torch.equal(left, right) for left, right in zip(before, after, strict=True))
    shared = [dict(model.named_parameters()) for model in models]
    assert shared[0].keys() == shared[1].keys()
    for name in shared[0]:
        if name != "output_head.weight":
            torch.testing.assert_close(shared[0][name], shared[1][name], atol=0, rtol=0)


def test_output_head_storage_gradients_and_input_embedding_are_independent():
    model = _model()
    embedding, head = model.input_encoder.skill_embed.weight, model.output_head.weight
    assert head is not embedding and head.data_ptr() != embedding.data_ptr()
    hidden = torch.arange(1, 9, dtype=torch.float32).reshape(1, -1).requires_grad_(True)
    model.compute_action_logits(hidden).square().sum().backward()
    assert embedding.grad is None
    assert head.grad is not None and torch.count_nonzero(head.grad) > 0
    assert hidden.grad is not None and torch.count_nonzero(hidden.grad) > 0
    embedding_before = embedding.detach().clone()
    with torch.no_grad():
        head.add_(.1)
    assert torch.equal(embedding, embedding_before)
    head_before = head.detach().clone()
    model.zero_grad(set_to_none=True)
    model.input_encoder.skill_embed(torch.tensor([1, 3])).sum().backward()
    assert embedding.grad is not None and head.grad is None
    with torch.no_grad():
        embedding.add_(.2)
    assert torch.equal(head, head_before)


@pytest.mark.parametrize("scale", (15.0, 2.5))
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_compute_action_logits_uses_fp32_cap_formula_and_independent_gradient(scale, dtype):
    model = _model(softcap=scale, dtype=dtype)
    reference = deepcopy(model)
    hidden = torch.linspace(-2, 2, 16, dtype=dtype).reshape(2, 8).requires_grad_(True)
    other = hidden.detach().clone().requires_grad_(True)
    actual = model.compute_action_logits(hidden)
    raw = F.linear(other, reference.output_head.weight).float()
    expected = scale * torch.tanh(raw / scale)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    target = torch.arange(1, actual.numel() + 1, dtype=torch.float32).reshape_as(actual)
    (actual * target).sum().backward()
    (expected * target).sum().backward()
    torch.testing.assert_close(hidden.grad, other.grad, atol=0, rtol=0)
    torch.testing.assert_close(model.output_head.weight.grad, reference.output_head.weight.grad, atol=0, rtol=0)
    assert model.input_encoder.skill_embed.weight.grad is None


def test_softcap_large_finite_logits_and_analytic_input_gradient():
    model = _model(actions=(1, 2), softcap=15.0)
    with torch.no_grad():
        model.output_head.weight.zero_()
        model.output_head.weight[0, 0] = 1
        model.output_head.weight[1, 0] = -1
    hidden = torch.zeros((5, 8), requires_grad=True)
    with torch.no_grad():
        hidden[:, 0] = torch.tensor([-1e20, -15., 0., 15., 1e20])
    actual = model.compute_action_logits(hidden)
    assert torch.isfinite(actual).all() and actual.abs().max() <= model.config.logit_softcap
    expected = 15 * torch.tanh(hidden[:, :1] / 15)
    torch.testing.assert_close(actual[:, :1], expected, atol=0, rtol=0)
    actual[:, 0].sum().backward()
    derivative = 1 - torch.tanh(hidden.detach()[:, 0] / 15).square()
    torch.testing.assert_close(hidden.grad[:, 0], derivative, atol=1e-7, rtol=1e-6)
    assert torch.count_nonzero(hidden.grad[:, 1:]) == 0
    assert torch.isfinite(model.output_head.weight.grad).all()


@pytest.mark.parametrize("scale", (1e-30, 1e38))
def test_extreme_valid_fp32_softcap_has_finite_outputs_and_hidden_gradients(scale):
    """合法 FP32 极端尺度既覆盖零点导数，也覆盖小幅非零输入。"""
    model = _model(actions=(1, 2), softcap=scale)
    with torch.no_grad():
        model.output_head.weight[0].fill_(.25)
        model.output_head.weight[1].fill_(-.125)
    hidden = torch.tensor([[0.] * 8, [.1] * 8], dtype=torch.float32, requires_grad=True)
    output = model.compute_action_logits(hidden)
    assert output.dtype == torch.float32 and torch.isfinite(output).all()
    assert output.abs().max() <= scale
    output.sum().backward()
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all()
    assert torch.count_nonzero(hidden.grad[0]) > 0
    assert model.output_head.weight.grad is not None
    assert torch.isfinite(model.output_head.weight.grad).all()


def test_repetition_is_applied_after_cap_and_action_legality_stays_external():
    repetition = RepetitionConfig(mode="blacklist", skills=("action_0",), penalty=7.0)
    model = _model(actions=(1, 2), repetition=repetition)
    with torch.no_grad():
        model.output_head.weight.fill_(1.)
    hidden = torch.ones((1, 8)) * 20
    batch = make_batch(model.data_spec)
    batch["history_action_keys"] = [["action_0", "action_0"]]
    capped = model.compute_action_logits(hidden)
    expected = apply_repetition_penalty(capped, batch, repetition)
    actual = model._score_current_hidden(hidden, batch)
    assert torch.equal(actual, expected)
    raw_penalized = apply_repetition_penalty(F.linear(hidden, model.output_head.weight), batch, repetition)
    assert not torch.equal(actual, 15 * torch.tanh(raw_penalized.float() / 15))
    assert actual[0, 0].item() == pytest.approx(capped[0, 0].item() - 7)
    illegal = {**batch, "action_legal_mask": torch.zeros_like(batch["action_legal_mask"])}
    assert torch.equal(model._score_current_hidden(hidden, illegal), actual)


@pytest.mark.parametrize("optimizer_name", ("adamw", "muon"))
def test_output_head_bf16_real_gradients_accumulate_master_and_continue_checkpoint(optimizer_name):
    model = _model(actions=(1, 2), dtype=torch.bfloat16)
    # 固定有限未饱和权重，让真正 softcap/CE 梯度产生小于 BF16 格点的更新。
    with torch.no_grad():
        model.output_head.weight.fill_(1.)
        model.output_head.weight[1].fill_(-.5)
    optimizer_config = OptimizerConfig(name=optimizer_name)
    optimizer = build_optimizer(model, optimizer_config, learning_rate=1e-5, weight_decay=0.0)
    assert isinstance(optimizer, FP32MasterOptimizer)
    groups = [group for group in optimizer.param_groups if "output_head.weight" in group["param_names"]]
    assert len(groups) == 1 and groups[0]["optimizer_name"] == "adamw" and groups[0]["lr"] == 1e-5
    weight = model.output_head.weight
    master = next(master for parameter, master in optimizer._master_pairs if parameter is weight)
    initial = weight.detach().clone()
    hidden = torch.linspace(.1, .8, 8, dtype=torch.bfloat16).reshape(1, 8)
    labels = torch.ones(1, dtype=torch.long)
    def step(current_model, current_optimizer):
        current_optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(current_model.compute_action_logits(hidden), labels).backward()
        gradient = current_model.output_head.weight.grad
        assert gradient is not None and torch.isfinite(gradient).all() and torch.count_nonzero(gradient) > 0
        current_optimizer.step()
    previous = master.detach().clone()
    for _ in range(4):
        step(model, optimizer)
        assert not torch.equal(master, previous)
        previous = master.detach().clone()
    assert torch.equal(weight, initial)
    assert not torch.equal(master, initial.float())
    checkpoint = make_checkpoint(model.data_spec, model.config, model_state_dict=deepcopy(model.state_dict()))
    restored_config = ModelConfig.from_saved(checkpoint["model_config"])
    restored = CausalPolicyModel(model.data_spec, restored_config, vocab_size=6).bfloat16()
    restored.load_state_dict(checkpoint["model_state_dict"], strict=True)
    restored_optimizer = build_optimizer(restored, optimizer_config, learning_rate=1e-5, weight_decay=0.0)
    restored_optimizer.load_state_dict(deepcopy(optimizer.state_dict()))
    for _ in range(8):
        step(model, optimizer)
        step(restored, restored_optimizer)
    torch.testing.assert_close(model.output_head.weight, restored.output_head.weight, atol=0, rtol=0)
    for left, right in zip(optimizer.state_dict()["master_weights"], restored_optimizer.state_dict()["master_weights"], strict=True):
        torch.testing.assert_close(left, right, atol=0, rtol=0)


def test_model_and_trace_helpers_cover_error_and_norm_paths():
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(d_model=7, n_layers=1, n_heads=2, ff_dim=16)
    with pytest.raises(TypeError, match="missing input_contract"):
        ModelCheckpoint.from_mapping({})
    checkpoint = make_checkpoint()
    checkpoint["model_config"] = []
    with pytest.raises(TypeError, match="missing model_config"):
        ModelConfig.from_saved(checkpoint.get("model_config"))
    for removed_key, raw_value in (
        ("scorer_use_raw_projection", True),
        ("scorer_use_raw_projection", False),
        ("scorer_use_candidate_hidden", True),
        ("scorer_use_candidate_hidden", False),
        ("position_id_semantics", "candidate_block_shared"),
        ("pair_embedding_dim", 192),
    ):
        checkpoint = make_checkpoint()
        checkpoint["model_config"][removed_key] = raw_value
        message = "model.pair_embedding_dim is removed" if removed_key == "pair_embedding_dim" else "removed model options"
        with pytest.raises(ValueError, match=message):
            ModelConfig.from_saved(checkpoint.get("model_config"))
    restored_config = ModelConfig.from_saved(make_checkpoint()["model_config"])
    assert restored_config.num_kv_heads == 1
    assert "scorer_use_candidate_hidden" not in asdict(restored_config)

    tokens = torch.zeros((1, 2, 4))

    encoder = attach_rope(nn.TransformerEncoder(
        TraceableTransformerEncoderLayer(
            d_model=4,
            nhead=2,
            dim_feedforward=8,
            dropout=0.0,
            batch_first=True,
        ),
        1,
        norm=nn.RMSNorm(4, eps=1e-5, elementwise_affine=False),
    ).eval())
    encoded = {
        "tokens": tokens,

        "valid": torch.cat((torch.ones((1, 1), dtype=torch.bool), torch.ones((1, 1), dtype=torch.bool)), dim=1),

    }
    trace = trace_encoder(encoder, encoded)
    assert trace.hidden.shape == tokens.shape
    assert len(trace.layer_hidden) == 1
    assert len(trace.attentions) == 1
    assert trace.attentions[0].shape[-2:] == (2, 2)


def test_model_defaults_to_pre_norm_gelu_with_parameterless_rms():
    from ccg_kernels.pytorch.backend import F
    from ccg_models.model import CausalPolicyModel

    model = CausalPolicyModel(
        make_encoder_spec(),
        ModelConfig(d_model=8, n_layers=2, n_heads=2, ff_dim=16),
        vocab_size=4,
    )

    layer = model.encoder.layers[0]
    assert layer.norm_first is True
    assert layer.activation is F.gelu
    for norm in (layer.norm1, layer.norm2, model.encoder.norm):
        assert isinstance(norm, nn.RMSNorm)
        assert norm.eps == 1e-5
        assert norm.elementwise_affine is False
        assert tuple(norm.parameters()) == ()
    assert layer.activation_checkpoint_ffn is False
    assert layer.activation_checkpoint_attention is False
