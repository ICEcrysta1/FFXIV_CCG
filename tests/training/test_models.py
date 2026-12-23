"""公共训练模型测试。"""

from __future__ import annotations

import pytest
from ccg_config.policy import ModelConfig
from ccg_config.precision import model_dtype
from ccg_config.training import (
    ValuePreferenceConfig,
)
from ccg_contracts.data_spec import DataSpec
from ccg_contracts.skill_vocab import SkillVocab
from ccg_data.collator import TrainingCollator
from ccg_runtime.pytorch.execution import autocast_context, move_batch

from common.policy.model import (
    CausalPolicyModel,
    build_causal_attention_mask,
)
from common.policy.model.layers.input_encoder import build_position_ids
from tests.training._causal_fixtures import make_batch, make_data_spec
from tests.training._common_fixtures import make_dataset as _make_dataset
from tests.training._common_fixtures import make_demo_pt as _make_demo_pt
from training.loop.dataloaders import _load_skill_values
from training.loop.losses.primary import primary_loss
from training.loop.losses.value_preference import (
    compute_value_preference_loss,
)


@pytest.mark.parametrize("scale", (1.2, 0.9))
def test_qk_rmsnorm_matches_independent_formula_and_gradients_at_small_norms(scale):
    """零向量、极小向量与不同 head 幅度都遵循 epsilon 公式，并保持有限梯度。"""
    torch = pytest.importorskip("torch")
    from common.policy.model.attention.attention_utils import normalize_qk

    torch.manual_seed(819)
    raw_query = torch.randn(1, 4, 3, 8, dtype=torch.float32)
    raw_key = torch.randn(1, 2, 3, 8, dtype=torch.float32)
    raw_query[:, 0] = 0
    raw_query[:, 1] *= 1e-10
    raw_query[:, 2] *= 1e4
    raw_key[:, 0] *= 1e-10
    actual_inputs = tuple(tensor.clone().requires_grad_(True) for tensor in (raw_query, raw_key))
    reference_inputs = tuple(tensor.clone().requires_grad_(True) for tensor in (raw_query, raw_key))
    actual = normalize_qk(*actual_inputs, scale=scale)
    epsilon = torch.finfo(torch.float32).eps
    reference = tuple(
        tensor * scale / (tensor.square().mean(-1, keepdim=True) + epsilon).sqrt()
        for tensor in reference_inputs
    )
    for left, right in zip(actual, reference):
        assert torch.isfinite(left).all()
        torch.testing.assert_close(left, right, rtol=2e-6, atol=2e-6)
    assert torch.count_nonzero(actual[0][:, 0]) == 0
    # epsilon 会衰减极小向量，不把所有 head 无条件顶到固定 RMS。
    assert (actual[0][:, 1].square().mean(-1).sqrt() < scale / 10).all()
    targets = tuple(torch.randn_like(tensor) for tensor in actual)
    actual_grad = torch.autograd.grad(sum((value * target).sum() for value, target in zip(actual, targets)), actual_inputs)
    reference_grad = torch.autograd.grad(sum((value * target).sum() for value, target in zip(reference, targets)), reference_inputs)
    for left, right in zip(actual_grad, reference_grad):
        assert torch.isfinite(left).all()
        torch.testing.assert_close(left, right, rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize("num_kv_heads,full_attention_residuals,scale", [
    (4, False, 1.2), (2, False, 1.2), (1, False, 1.2), (1, True, 0.7),
])
def test_qk_head_rmsnorm_follows_rope_and_matches_trace_attention(
    monkeypatch, num_kv_heads, full_attention_residuals, scale,
):
    """用实际 attention 边界与独立公式验证 head 范数、位置和 trace 权重。"""
    torch = pytest.importorskip("torch")
    from common.policy.model.execution import causal_encoder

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
    torch = pytest.importorskip("torch")
    from common.policy.model.execution.causal_encoder import run_causal_encoder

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
        hidden, _, _ = run_causal_encoder(model.encoder, {
            "tokens": tokens, "valid": valid, "position_ids": positions,
        })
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
    torch = pytest.importorskip("torch")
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
    torch = pytest.importorskip("torch")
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


def test_common_model_uses_pt_dimensions_and_job_route(tmp_path):
    pytest.importorskip("torch")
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
    torch = pytest.importorskip("torch")
    if precision == "bf16" and (
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()
    ):
        pytest.skip("CUDA BF16 is unavailable")
    device = torch.device("cuda" if precision == "bf16" else "cpu")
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
    model.encoder.to(dtype=model_dtype(precision))
    model.output_head.to(dtype=model_dtype(precision))
    model.enable_activation_checkpoint_attention()
    model.enable_activation_checkpoint_ffn()
    batch = move_batch(TrainingCollator()([dataset[0], dataset[1]]), device)
    from ccg_data.encoding.context_encoding import ContextEncoder

    batch = ContextEncoder(dataset.normalizer, dataset.schema, layout=dataset.state_layout).to(device=device).encode(batch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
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


def test_position_ids_are_logical_sequential_when_all_tokens_are_valid():
    torch = pytest.importorskip("torch")
    position_ids = build_position_ids(prefix_valid=torch.ones((1, 7), dtype=torch.bool))[0].tolist()
    assert position_ids == [0, 1, 2, 3, 4, 5, 6, 7]


def test_position_ids_ignore_right_padding_per_sample():
    torch = pytest.importorskip("torch")
    position_ids = build_position_ids(prefix_valid=torch.tensor([
        [True] * 4 + [False] * 7,
        [True] * 9 + [False] * 2,
    ]))
    assert position_ids.tolist() == [
        [0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 4],
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 9],
    ]


def test_position_ids_count_valid_tokens_without_right_padding():
    torch = pytest.importorskip("torch")
    position_ids = build_position_ids(prefix_valid=torch.tensor([
        [False, True, True, False, False, True, True, False, False, True, True],
    ]))
    assert position_ids.tolist() == [[0, 0, 1, 0, 0, 2, 3, 0, 0, 4, 5, 6]]


def test_rope_logits_are_invariant_to_other_samples_right_padding():
    torch = pytest.importorskip("torch")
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
    torch = pytest.importorskip("torch")
    mask = build_causal_attention_mask(token_count=6, device=torch.device("cpu"))
    assert mask.shape == (6, 6)
    torch.testing.assert_close(mask, torch.ones((6, 6), dtype=torch.bool).triu(1))
    assert not mask[-1].any()


def test_model_encode_with_attention_returns_per_head_weights():
    torch = pytest.importorskip("torch")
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


def test_value_preference_only_pushes_high_value_label_against_lower_value_legal_actions():
    torch = pytest.importorskip("torch")
    config = ValuePreferenceConfig(enabled=True, loss_weight=0.05, margin_scale=0.25)
    batch = {
        "action_values": torch.tensor([[2.0, 1.0, 1.0]]),
        "action_legal_mask": torch.tensor([[True, True, True]]),
        "label_index": torch.tensor([0]),
    }

    unranked = compute_value_preference_loss(
        torch.zeros((1, 3)), batch, config
    )
    ranked = compute_value_preference_loss(
        torch.tensor([[1.0, 0.0, 0.0]]), batch, config
    )

    assert ranked < unranked

    batch["label_index"] = torch.tensor([1])
    assert compute_value_preference_loss(
        torch.zeros((1, 3)), batch, config
    ).item() == pytest.approx(0.0)


def test_value_preference_requires_runtime_job_values():
    torch = pytest.importorskip("torch")
    config = ValuePreferenceConfig(enabled=True, loss_weight=0.05, margin_scale=0.25)

    with pytest.raises(ValueError, match="runtime action values"):
        compute_value_preference_loss(
            torch.zeros((1, 1)),
            {"label_index": torch.tensor([0]), "action_legal_mask": torch.ones((1, 1), dtype=torch.bool)},
            config,
        )


def test_value_preference_loads_values_from_job_yaml():
    values = _load_skill_values("machinist")

    assert values["full_metal_field"] == pytest.approx(2.0)
    assert values["heated_split_shot"] == pytest.approx(1.0)
    assert values["ogcd_wait"] == pytest.approx(1.0)
