"""训练热路径优化的等价性、调用次数与同步边界回归。"""

from collections import Counter
from copy import deepcopy

import pytest
import torch

from common.policy.config import ModelConfig
from common.policy.data.encoding.context_encoding import ContextEncoder, raw_state_delta
from common.policy.model import repetition as repetition_module
from common.policy.model.attention import (
    attention_variants as attention_variants_module,
)
from common.policy.model.attention.position_encoding import RotaryPositionEncoding
from common.policy.model.execution import causal_encoder as causal
from common.policy.model.layers.attention_residual import FullAttentionResidual
from common.policy.model.layers.transformer import TraceableTransformerEncoderLayer
from common.pytorch.runtime import move_batch
from common.training.metrics import MetricAccumulator
from tests.training._causal_fixtures import (
    make_batch,
    make_data_spec,
    make_input_contract,
)
from training.data.collator import TrainingCollator
from training.loop import epochs


def _layer(*, norm_first=True, activation="swiglu", kv_heads=1, dropout=0.0):
    return TraceableTransformerEncoderLayer(
        d_model=8, nhead=4, num_kv_heads=kv_heads, dim_feedforward=12,
        norm_first=norm_first, activation=activation, batch_first=True, dropout=dropout,
    )


def _encoded(tokens, prefix_length):
    prefix_valid = torch.ones((2, prefix_length), dtype=torch.bool)
    prefix_valid[1] = False
    return {
        "tokens": tokens,
        "prefix_length": prefix_length,
        "valid": torch.cat((prefix_valid, torch.tensor([[True, False], [False, False]])), dim=1),
        "position_ids": torch.arange(tokens.shape[1]).expand(2, -1),
    }


def _reference_causal_layer(layer, encoded, rope):
    """用完整矩阵和显式 KV 扩展验证因果层的输出及梯度。"""
    from common.policy.model.attention.attention_masks import build_allowed_mask
    values = layer.norm1(encoded["tokens"]) if layer.norm_first else encoded["tokens"]
    query, key, value = causal.project_qkv(layer.self_attn, values)
    query, key = causal.rotate_qk(
        rope, causal.split_heads(query, 4),
        causal.split_heads(key, causal.kv_head_count(layer.self_attn)),
        encoded["position_ids"], encoded["position_ids"],
    )
    # 独立公式覆盖投影和 RoPE 后的逐 head RMSNorm，不复用正式 helper。
    query = query / (query.square().mean(-1, keepdim=True) + torch.finfo(query.dtype).eps).sqrt()
    key = key / (key.square().mean(-1, keepdim=True) + torch.finfo(key.dtype).eps).sqrt()
    query = query * layer.qk_norm_scale
    key = key * layer.qk_norm_scale
    value = causal.split_heads(value, causal.kv_head_count(layer.self_attn))
    factor = 4 // causal.kv_head_count(layer.self_attn)
    key = key.repeat_interleave(factor, dim=1)
    value = value.repeat_interleave(factor, dim=1)
    allowed = build_allowed_mask(
        encoded["valid"], query_count=values.shape[1],
        key_count=values.shape[1], causal=True,
    )
    attended = torch.nn.functional.scaled_dot_product_attention(
        query, key, value, attn_mask=allowed, dropout_p=0.0,
    )
    attended = layer.self_attn.out_proj(attended.transpose(1, 2).reshape_as(values))
    return causal.finish_layer(layer, encoded["tokens"], attended)


@pytest.mark.parametrize("norm_first", (True, False))
@pytest.mark.parametrize("activation", ("gelu", "swiglu"))
@pytest.mark.parametrize("kv_heads", (1, 2, 4))
@pytest.mark.parametrize("prefix_length", (0, 3))
def test_causal_layer_matches_explicit_attention_outputs_and_gradients(norm_first, activation, kv_heads, prefix_length):
    torch.manual_seed(12)
    layer = _layer(norm_first=norm_first, activation=activation, kv_heads=kv_heads).double()
    reference = deepcopy(layer)
    tokens = torch.randn(2, prefix_length + 2, 8, dtype=torch.float64, requires_grad=True)
    reference_tokens = tokens.detach().clone().requires_grad_()
    rope = RotaryPositionEncoding(2)
    encoded = _encoded(tokens, prefix_length)
    actual = causal.run_causal_layer(
        layer, tokens, key_valid=encoded["valid"],
        position_ids=encoded["position_ids"],
        rotary_position_encoding=rope, force_explicit_mask=True,
    )[0]
    expected = _reference_causal_layer(reference, _encoded(reference_tokens, prefix_length), rope)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-9)
    probe = torch.randn_like(actual)
    (actual * probe).sum().backward()
    (expected * probe).sum().backward()
    torch.testing.assert_close(tokens.grad, reference_tokens.grad, atol=1e-10, rtol=1e-8)
    for actual_param, expected_param in zip(layer.parameters(), reference.parameters()):
        torch.testing.assert_close(actual_param.grad, expected_param.grad, atol=1e-10, rtol=1e-8)


@pytest.mark.parametrize("empty", (True, False))
def test_packed_input_preserves_sequence_boundaries_and_projection_gradients(empty):
    from common.policy.model.layers.input_encoder import CausalInputEncoder

    torch.manual_seed(45)
    spec = make_data_spec(num_scene_types=2)
    layer = CausalInputEncoder(spec, ModelConfig(d_model=64, n_heads=4), vocab_size=3)
    batch = make_batch(spec, batch_size=3, history_length=0 if empty else 3, scene_length=0 if empty else 2)
    if not empty:
        batch["history_mask"][0] = False
        batch["history_mask"][1, -1] = False
        batch["scene_mask"][0] = False
        batch["scene_mask"][2, 1] = False
        batch["scene_types"][1, 1] = 1
        batch["history_dead_positions"] = torch.tensor([[0, 0], [1, 1], [0, 3]])
        batch["history_dead_mask"] = torch.tensor([[False, False], [True, True], [True, True]])
        for name in ("history_state_vectors", "current_state_vectors", "history_skill_features", "scene_vectors"):
            batch[name].normal_()
    dense = layer(batch)
    valid = dense["valid"]
    batch.update(_packed_count=int(valid.sum()), _history_count=int(batch["history_mask"].sum()),
                 _death_count=int(batch["history_dead_mask"].sum()))
    packed = layer(batch, packed=True)
    torch.testing.assert_close(packed["cu_seqlens"][1:], valid.sum(1).cumsum(0, dtype=torch.int32))
    torch.testing.assert_close(packed["position_ids"][0], dense["position_ids"][valid])
    actual, expected = packed["tokens"][0], dense["tokens"][valid]
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)
    params = tuple(layer.parameters())
    torch.testing.assert_close(
        torch.autograd.grad(actual, params, grad, allow_unused=True),
        torch.autograd.grad(expected, params, grad, allow_unused=True),
        atol=1e-5, rtol=1e-5,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 变长注意力")
@pytest.mark.parametrize("width,kv_heads", ((64, 1), (56, 4), (520, 2)))
def test_packed_current_state_matches_masked_attention_and_gradients(width, kv_heads):
    from common.policy.model import CausalPolicyModel

    if not torch.cuda.is_bf16_supported() or not torch.backends.cuda.is_flash_attention_available():
        pytest.skip("需要支持 BF16 和 FlashAttention 的显卡")
    torch._dynamo.reset()
    torch.manual_seed(42)
    config = ModelConfig(
        d_model=width, n_heads=4, num_kv_heads=kv_heads, n_layers=2, ff_dim=96, dropout=0.0,
        transformer_activation="swiglu", full_attention_residuals=False,
    )
    encoder = CausalPolicyModel(make_data_spec(), config, vocab_size=3).encoder.cuda().train()
    # 短历史、只有当前状态和完整历史同时出现，末尾状态与前缀之间包含补齐。
    valid = torch.tensor([[1, 1, 0, 0, 1], [0, 0, 0, 0, 1], [1, 1, 1, 1, 1]], device="cuda", dtype=torch.bool)
    tokens = torch.randn(3, 5, width, device="cuda", requires_grad=True)
    encoded = {"tokens": tokens, "valid": valid, "position_ids": valid.long().cumsum(1) - 1}
    probe = torch.randn_like(tokens[:, -1])
    shapes = []
    hook = encoder.layers[-1].linear1.register_forward_pre_hook(lambda _, args: shapes.append(args[0].shape))
    results = []
    for packed in (True, False):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = causal.run_causal_encoder(encoder, encoded, current_only=packed)[0]
        if not packed:
            hidden = hidden[:, -1]
        grads = torch.autograd.grad((hidden * probe).sum(), (tokens, *encoder.parameters()))
        results.append((hidden, grads[0], torch.cat([g.flatten() for g in grads[1:]])))
    hook.remove()
    assert shapes == [(1, 3, width), (3, 5, width)]
    assert results[0][1][~valid].count_nonzero() == 0
    for actual, expected in zip(*results, strict=True):
        assert (actual - expected).norm() < 0.03 * expected.norm()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 计算图")
@pytest.mark.parametrize("width", (64, 56))
def test_packed_training_graph_replays_with_new_lengths_and_weights(width):
    from common.policy.model import CausalPolicyModel

    if not torch.cuda.is_bf16_supported() or not torch.backends.cuda.is_flash_attention_available():
        pytest.skip("需要支持 BF16 和 FlashAttention 的显卡")
    torch._dynamo.reset()
    torch.manual_seed(42)
    config = ModelConfig(
        d_model=width, n_heads=4, num_kv_heads=1, n_layers=2, ff_dim=96, dropout=0.0,
        transformer_activation="swiglu", full_attention_residuals=False,
    )
    encoder = CausalPolicyModel(make_data_spec(), config, vocab_size=3).encoder.cuda().train()
    graph = causal.capture_training_graph(encoder, 3, 16, torch.bfloat16)
    seen = []

    def replay(*inputs):
        output = graph(*inputs)
        seen.append(output is not None)
        return output

    # 交替图的执行顺序，随后覆盖满长批次、尾批和超出捕获批量的动态路径。
    for lengths in ([1, 4, 16], [9, 8, 10], [8, 7, 4], [16, 16, 16], [6], [7, 8, 6, 3]):
        tokens = torch.randn(len(lengths), 16, width, device="cuda", requires_grad=True)
        valid = torch.arange(16, device="cuda") < torch.tensor(lengths, device="cuda")[:, None] - 1
        valid[:, -1] = True
        probe = torch.randn_like(tokens[:, -1])
        results = []
        for runner in (replay, None):
            encoded = {"tokens": tokens, "valid": valid}
            if runner is not None:
                encoded["_packed_count"] = sum(lengths)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hidden = causal.run_causal_encoder(encoder, encoded, current_only=True, training_graph=runner)[0]
            grads = torch.autograd.grad((hidden * probe).sum(), (tokens, *encoder.parameters()))
            results.append((hidden, grads[0], torch.cat([g.flatten() for g in grads[1:]])))
        assert results[0][1][~valid].count_nonzero() == 0
        for actual, expected in zip(*results, strict=True):
            assert (actual - expected).norm() < 0.03 * expected.norm()
        with torch.no_grad():
            encoder.layers[0].linear1.weight.mul_(0.8)
    assert seen == [True, True, True, True, True, False]


def test_shared_projections_and_single_causal_sdpa_run_once(monkeypatch):
    encoder = torch.nn.TransformerEncoder(_layer(), 1, enable_nested_tensor=False)
    encoder.rotary_position_encoding = RotaryPositionEncoding(2)
    layer = encoder.layers[0]
    counts = Counter()
    handles = []
    for name, module in (
        ("norm1", layer.norm1), ("norm2", layer.norm2),
        ("q", layer.self_attn.q_proj), ("k", layer.self_attn.k_proj),
        ("v", layer.self_attn.v_proj), ("out", layer.self_attn.out_proj),
        ("ff_up", layer.linear1), ("ff_gate", layer.gate_proj), ("ff_down", layer.linear2),
    ):
        handles.append(module.register_forward_hook(lambda _m, _i, _o, name=name: counts.update([name])))
    original_sdpa = attention_variants_module.scaled_dot_product_attention

    def counted_sdpa(*args, **kwargs):
        counts["sdpa"] += 1
        return original_sdpa(*args, **kwargs)

    monkeypatch.setattr(attention_variants_module, "scaled_dot_product_attention", counted_sdpa)
    causal.run_causal_encoder(encoder, _encoded(torch.randn(2, 5, 8), 3))
    for handle in handles:
        handle.remove()
    assert counts.pop("sdpa") == 1
    assert len(counts) == 9
    assert set(counts.values()) == {1}


def test_full_attention_residual_aggregates_each_depth_once_and_preserves_trace():
    """六层只执行十三个深度聚合，同时对齐独立公式和逐层 trace。"""
    torch.manual_seed(30)
    encoder = torch.nn.TransformerEncoder(
        _layer(), 6, norm=torch.nn.RMSNorm(8, eps=1e-5, elementwise_affine=False),
        enable_nested_tensor=False,
    ).double().eval()
    encoder.rotary_position_encoding = RotaryPositionEncoding(2)
    encoder.attention_residual = FullAttentionResidual(d_model=8, num_queries=13).double()
    with torch.no_grad():
        encoder.attention_residual.pseudo_queries.normal_(std=0.15)
        for norm in encoder.attention_residual.key_norms:
            norm.weight.uniform_(0.8, 1.2)
    reference = deepcopy(encoder)
    encoded = _encoded(torch.randn(2, 5, 8, dtype=torch.float64), 3)
    calls = []
    hook = encoder.attention_residual.register_forward_pre_hook(
        lambda _module, args: calls.append((args[1], len(args[0])))
    )

    def aggregate(sources, query_index):
        # 独立堆叠公式覆盖 key 仿射、未缩放点积、depth softmax 与 raw value。
        values = torch.stack(sources)
        norm = reference.attention_residual.key_norms[query_index]
        keys = values / (values.square().mean(-1, keepdim=True) + torch.finfo(values.dtype).eps).sqrt()
        keys = keys * norm.weight
        query = reference.attention_residual.pseudo_queries[query_index]
        weights = (keys * query).sum(-1).softmax(dim=0)
        return (weights.unsqueeze(-1) * values).sum(0)

    with torch.no_grad():
        sources = [encoded["tokens"]]
        hidden = aggregate(sources, 0)
        expected_layers = []
        for index, layer in enumerate(reference.layers):
            query, key, value = causal.project_qkv(layer.self_attn, layer.norm1(hidden))
            query, key = causal.rotate_qk(
                reference.rotary_position_encoding,
                causal.split_heads(query, layer.self_attn.num_heads),
                causal.split_heads(key, causal.kv_head_count(layer.self_attn)),
                encoded["position_ids"], encoded["position_ids"],
            )
            query, key = causal.normalize_qk(query, key, scale=layer.qk_norm_scale)
            attended, _ = attention_variants_module.run_head_attention(
                layer, query, key, causal.split_heads(value, causal.kv_head_count(layer.self_attn)),
                key_valid=encoded["valid"], causal=True, collect_attention=False,
            )
            sources.append(layer.dropout1(attended))
            sources.append(layer._ff_block(layer.norm2(aggregate(sources, 2 * index + 1))))
            hidden = aggregate(sources, 2 * index + 2)
            expected_layers.append(hidden)
        expected = reference.norm(hidden)
        actual = causal.run_causal_encoder(encoder, encoded)[0]
        assert calls == [(index, index + 1) for index in range(13)]
        calls.clear()
        traced, layer_hidden, attentions = causal.run_causal_encoder(
            encoder, encoded, collect_attention=True,
        )
    hook.remove()

    assert calls == [(index, index + 1) for index in range(13)]
    assert len(layer_hidden) == len(attentions) == 6
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(traced, expected, rtol=1e-10, atol=1e-10)
    for actual_hidden, expected_hidden in zip(layer_hidden, expected_layers):
        torch.testing.assert_close(actual_hidden, expected_hidden, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("mode", ("whitelist", "blacklist"))
def test_prepared_repetition_reuses_cached_mask_in_fixed_action_order(mode, monkeypatch):
    config = repetition_module.RepetitionConfig(mode=mode, skills=("b",), penalty=1.25)
    batch = {
        "action_legal_mask": torch.ones((5, 4), dtype=torch.bool),
        "action_keys": [["a", "b", "ogcd_wait", "c"]] * 5,
        "history_action_keys": [["a", "ogcd_wait"], ["a"], [], ["ogcd_wait"], ["b", "ogcd_wait", "ogcd_wait"]],
    }
    prepared = repetition_module.prepare_repetition_penalty(batch, config)
    assert "repetition_penalty_mask" not in batch
    expected = (
        [[True, False, False, False], [True, False, False, False], [False] * 4, [False] * 4, [False] * 4]
        if mode == "whitelist" else
        [[False] * 4, [False] * 4, [False] * 4, [False] * 4, [False, True, False, False]]
    )
    assert prepared["repetition_penalty_mask"].tolist() == expected
    moved = move_batch(prepared, torch.device("cpu"))

    def reject_rebuild(*_args, **_kwargs):
        pytest.fail("forward must reuse the prepared repetition mask")

    monkeypatch.setattr(repetition_module, "_build_repetition_mask_cpu", reject_rebuild)
    for _ in range(2):
        logits = torch.randn(5, 4, requires_grad=True)
        actual = repetition_module.apply_repetition_penalty(logits, moved, config)
        torch.testing.assert_close(actual, logits - torch.tensor(expected) * config.penalty)
        actual.sum().backward()
        assert torch.equal(logits.grad, torch.ones_like(logits))


def test_repetition_cache_is_bounded_and_policy_changes_rebuild_mask():
    first = repetition_module.RepetitionConfig("blacklist", ("a",), 1.0)
    second = repetition_module.RepetitionConfig("blacklist", ("b",), 2.0)
    batch = {"action_legal_mask": torch.ones((1, 2), dtype=torch.bool), "action_keys": [["a", "b"]], "history_action_keys": [["a"]]}
    prepared = repetition_module.prepare_repetition_penalty(batch, first)
    assert not repetition_module.build_repetition_penalty_mask(prepared, second, device="cpu").any()
    assert repetition_module._action_penalty_indices.cache_info().maxsize == 128
    # 调用方修改输入后重新准备，不能复用旧的最近动作快照。
    prepared["history_action_keys"] = [["b"]]
    refreshed = repetition_module.prepare_repetition_penalty(prepared, first)
    assert not refreshed["repetition_penalty_mask"].any()


def _sample(history_length, scene_length):
    spec = make_data_spec(base_state_dim=3, scene_dim=3)
    values = make_batch(spec, history_length=history_length, scene_length=scene_length)
    sample = {key: value[0] for key, value in values.items()}
    sample.update(metadata={}, label_action_key=spec.action_keys[0], label_index=0)
    sample["action_keys"] = list(spec.action_keys)
    sample["history_action_keys"] = [spec.action_keys[0]] * history_length
    sample["action_values"] = torch.ones(spec.num_actions)
    states = torch.arange(history_length * 3, dtype=torch.float32).reshape(history_length, 3)
    nulls = torch.zeros_like(states, dtype=torch.bool)
    deltas, resets = raw_state_delta(states, nulls)
    if history_length > 1:
        deltas[1:], resets[1:] = raw_state_delta(states[1:], nulls[1:], states[:-1], nulls[:-1])
    sample = {key: value for key, value in sample.items() if not key.startswith("history_")}
    for name, value in (
        ("skill_ids", torch.arange(1, history_length + 1, dtype=torch.int32)),
        ("skill_features", torch.zeros(history_length, spec.skill_feature_dim)),
        ("state_abs_values", states), ("state_delta_values", deltas),
        ("state_null_mask", nulls), ("state_delta_reset_mask", resets),
        ("state_skill_state", torch.zeros((history_length, spec.state_dim - spec.base_state_dim), dtype=torch.float32)),
    ):
        sample["history_bank_" + name] = torch.cat((value.new_zeros((1, *value.shape[1:])), value))
    sample.update(history_length=history_length, history_end=history_length + 1,
                  history_bank_id=str(id(sample)),
                  history_bank_action_keys=("", *([spec.action_keys[0]] * history_length)))
    combined = sample.pop("current_state_vectors")
    sample["current_state_abs_values"] = combined[:spec.base_state_dim]
    sample["current_state_skill_state"] = combined[spec.base_state_dim:]
    sample.pop("current_state_reset_mask")
    sample["current_state_delta_values"] = torch.zeros(spec.base_state_dim)
    sample["current_state_delta_reset_mask"] = torch.zeros(spec.base_state_dim, dtype=torch.bool)
    sample["_history_budget"] = {
        "context_capacity": ModelConfig.context_capacity,
        "total_history": history_length,
        "request_times": tuple(states[:, 0].tolist()),
        "scene_end_times": (200.0,) * scene_length,
        "current_request_time": float(sample["current_state_abs_values"][0]),
    }
    sample.pop("scene_vectors")
    sample["scene_abs_values"] = torch.tensor([0.0, 200.0, 200.0]).expand(scene_length, -1).clone()
    return sample


@pytest.mark.parametrize("lengths", (((0, 0), (0, 0)), ((1, 2), (3, 0)), ((2, 1), (2, 1))))
def test_native_padding_preserves_values_dtypes_empty_shapes_and_null_mask(lengths):
    samples = [_sample(*length) for length in lengths]
    originals = deepcopy(samples)
    contract = make_input_contract(make_data_spec(base_state_dim=3, scene_dim=3))
    encoder = ContextEncoder(contract.create_normalizer(), contract.schema, layout=contract.schema.state_layout(tuple(contract.data_spec["action_keys"])))
    expected = [encoder.encode(TrainingCollator()([sample])) for sample in samples]
    prepared = TrainingCollator(plan_packing=True)(samples)
    batch = encoder.encode(prepared)
    assert prepared["_scene_width"] == batch["scene_mask"].shape[1]
    assert prepared["_packed_count"] == int(
        batch["scene_mask"].sum() + 2 * batch["history_mask"].sum() + batch["history_dead_mask"].sum()
    ) + len(samples)
    for kind, key in (("history", "history_skill_ids"), ("scene", "scene_vectors")):
        sizes = [sample[key].shape[1] for sample in expected]
        expected_mask = [[index < length for index in range(max(sizes))] for length in sizes]
        assert batch[f"{kind}_mask"].tolist() == expected_mask
    for key, pad_value in (("history_skill_ids", 0), ("history_skill_features", 0), ("history_state_vectors", 0), ("history_state_null_mask", True), ("scene_vectors", 0), ("scene_types", 0)):
        assert batch[key].dtype == expected[0][key].dtype
        for index, sample in enumerate(expected):
            length = sample[key].shape[1]
            torch.testing.assert_close(batch[key][index, :length], sample[key][0])
            assert (batch[key][index, length:] == pad_value).all()
    for index, sample in enumerate(samples):
        for key, value in sample.items():
            if isinstance(value, torch.Tensor):
                assert torch.equal(value, originals[index][key])


def test_compact_padding_mask_and_history_truncation_stay_aligned():
    sample = _sample(3, 0)
    compact = dict(sample, history_bank_action_keys=("", "a", "b", "ogcd_wait"))

    class KeepTwo:
        def random(self):
            return 0.0

        def randint(self, _start, _end):
            return 2

    collator = TrainingCollator(
        history_truncation_enabled=True, history_truncation_probability=1.0, rng=KeepTwo(), plan_packing=True,
    )
    batch = collator([compact, dict(compact, history_end=0, history_length=0)])
    assert batch["_packed_count"] == 6
    assert batch["history_lengths"].tolist() == [2, 0]
    assert batch["history_mask"].tolist() == [[True, True], [False, False]]
    assert batch["history_action_keys"] == [["b", "ogcd_wait"], []]
    assert batch["history_bank_skill_ids"].data_ptr() == compact["history_bank_skill_ids"].data_ptr()


def test_repetition_preparation_follows_history_truncation_in_fixed_action_space():
    class Augmentation:
        def random(self):
            return 0.0

        def randint(self, _start, _end):
            return 2

    sample = _sample(3, 0)
    sample["history_bank_action_keys"] = ("", "a", "b", "ogcd_wait")
    sample["action_keys"] = ["a", "b", "ogcd_wait"]
    sample["label_action_key"] = "a"
    sample["action_values"] = torch.ones(3)
    sample["action_legal_mask"] = torch.ones(3, dtype=torch.bool)
    collator = TrainingCollator(
        history_truncation_enabled=True, history_truncation_probability=1.0,
        rng=Augmentation(),
    )
    config = repetition_module.RepetitionConfig("blacklist", ("b",), 1.0)
    prepared = repetition_module.prepare_repetition_penalty(collator([sample]), config)
    assert prepared["history_action_keys"] == [["b", "ogcd_wait"]]
    assert prepared["action_keys"] == [["a", "b", "ogcd_wait"]]
    assert prepared["repetition_penalty_mask"].tolist() == [[False, True, False]]


def test_metric_accumulator_reads_once_and_does_not_retain_graph(monkeypatch):
    totals = MetricAccumulator(("loss", "accuracy"), device="cpu")
    calls = []
    original_cpu = torch.Tensor.cpu

    def record_cpu(value, *args, **kwargs):
        calls.append(value.shape)
        return original_cpu(value, *args, **kwargs)

    def reject_item(*_args, **_kwargs):
        pytest.fail("metric accumulation must not call item")

    monkeypatch.setattr(torch.Tensor, "cpu", record_cpu)
    monkeypatch.setattr(torch.Tensor, "item", reject_item)
    totals.update({"loss": torch.tensor(2.0, requires_grad=True), "accuracy": torch.tensor(0.5)}, weight=3)
    totals.update({"loss": torch.tensor(4.0, requires_grad=True), "accuracy": torch.tensor(1.0)}, weight=1)
    assert not calls
    assert totals.totals.grad_fn is None
    assert not totals.totals.requires_grad
    assert totals.mean() == {"loss": 2.5, "accuracy": 0.625}
    assert calls == [torch.Size([2])]
    assert MetricAccumulator(("loss",), device="cpu").mean() == {"loss": 0.0}


@pytest.mark.parametrize("train", (True, False))
def test_epoch_metrics_keep_sample_weighting_and_prepare_repetition(train, monkeypatch):
    class Policy(torch.nn.Module):
        repetition = repetition_module.RepetitionConfig("blacklist", ("a",), 1.0)

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, batch):
            assert "repetition_penalty_mask" in batch
            count = batch["label_index"].shape[0]
            margin = torch.log(torch.expm1(torch.tensor(float(count))))
            logits = torch.stack((
                torch.zeros(count),
                self.weight * margin.expand(count),
            ), dim=1)
            return {"logits": logits, "top1_accuracy": self.weight.detach() * (count / 4), "top3_accuracy": self.weight.detach()}

    def reject_item(*_args, **_kwargs):
        pytest.fail("epoch must not read individual device scalars")

    model = Policy()
    optimizer = torch.optim.SGD(model.parameters(), lr=0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    batches = [{"label_index": torch.zeros(count, dtype=torch.long),
                "action_legal_mask": torch.ones((count, 2), dtype=torch.bool)} for count in (3, 1)]
    monkeypatch.setattr(torch.Tensor, "item", reject_item)
    if train:
        metrics = epochs.train_epoch(model, batches, optimizer, scheduler, torch.device("cpu"))
    else:
        metrics = epochs.validate(model, batches, torch.device("cpu"))
    assert metrics == pytest.approx({"loss": 2.5, "cross_entropy_loss": 2.5, "value_preference_loss": 0.0, "top1_accuracy": 0.625, "top3_accuracy": 1.0})
