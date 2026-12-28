"""模型推理 KV-Cache 测试。"""

from __future__ import annotations

from copy import deepcopy

import pytest
import torch
from ccg_contracts.data_spec import DataSpec
from ccg_contracts.policy import ModelConfig
from ccg_fixtures.model import (
    make_kv_batch,
    make_kv_model,
    make_state_groups,
)
from ccg_kernels.kv_cache.prefix import TransformerKVCache
from ccg_models.model import CausalPolicyModel
from torch.utils._triton import has_triton


def _make_model_pair(**options):
    model = make_kv_model(**options)
    return model, deepcopy(model)


def _record_query_widths(model):
    widths = []
    model.encoder.rotary_position_encoding.register_forward_pre_hook(
        lambda _module, args: widths.append(args[0].shape[2]),
    )
    return widths


@pytest.mark.skipif(not torch.cuda.is_available() or not has_triton(), reason="需要 CUDA Triton 前缀比较")
def test_first_prefix_mismatch_preserves_rows_and_positions(monkeypatch):
    from ccg_kernels.kv_cache import prefix_cuda

    compare = prefix_cuda.reusable_lengths
    launches = []

    def record(*args):
        launches.append(args[-1])
        return compare(*args)

    monkeypatch.setattr(prefix_cuda, "reusable_lengths", record)
    width = 73
    original = torch.randn(5, width, 24)
    tokens = torch.cat((original, torch.zeros(5, 1, 24)), dim=1)
    previous_valid = torch.ones(5, width, dtype=torch.bool)
    valid = previous_valid.clone()
    previous_positions = torch.arange(width).repeat(5, 1)
    positions = torch.cat((previous_positions, torch.zeros(5, 1, dtype=torch.long)), dim=1)
    tokens[0, 46, 23] += 1
    tokens[0, 15, 20] += 1
    tokens[1, 61, 0] = float("nan")
    positions[2, 47] = 0
    valid[3, 11] = False
    previous_valid[3, 25] = False

    cache = TransformerKVCache(original.cuda(), previous_valid.cuda(), previous_positions.cuda(), (), ())

    assert cache.reusable_lengths(tokens.cuda(), valid.cuda(), positions.cuda()).tolist() == [15, 61, 47, 11, width]
    assert cache.reusable_lengths(tokens.cuda(), valid[-1:].cuda(), positions.cuda()).tolist() == [15, 61, 47, 25, width]
    assert launches == [width]


@torch.no_grad()
def test_shared_context_reanchor_and_scene_clip_rebuild_kv():
    """分块重置重新选择 ABS 锚点和 scene view，完整前向与 KV 前向保持一致。"""
    from ccg_contracts.schema import SceneWindowSchema, TrainingSchema
    from ccg_data.encoding.context_encoding import ContextEncoder
    from ccg_data.encoding.history_window import history_window_length
    from ccg_data.encoding.normalization import NormalizerConfig
    from ccg_data.encoding.normalizer import Normalizer
    from ccg_kernels.normalization.state import raw_state_delta

    schema = TrainingSchema(
        scene_context_mode="absolute", skill_history_fields=("kind",),
        state_groups=make_state_groups({"player_state": (
            "previous_action_after.time_seconds", "request_state.time_seconds", "request_state.mp",
        )}, ("fire_iii", "fire_iv", "blizzard_iii")), state_snapshots=("previous_action_after", "request_state"),
        scene_windows=(SceneWindowSchema.from_feature_keys(
            context_key="targetable", scene_type_id=0,
            feature_keys=("start_offset_seconds", "end_offset_seconds", "duration_seconds"),
        ),),
    )
    spec = DataSpec(
        job_tag="black_mage", num_actions=3, base_state_dim=3, state_dim=schema.state_layout(("fire_iii", "fire_iv", "blizzard_iii")).state_dim, scene_dim=3,
        skill_feature_dim=2, num_scene_types=1,
        action_keys=("fire_iii", "fire_iv", "blizzard_iii"), action_to_vocab_id=(1, 2, 3),
        action_is_gcd=(True, True, True), skill_feature_names=("potency", "cast_time.seconds"),
    )
    config = ModelConfig(
        d_model=16, n_layers=2, n_heads=2, num_kv_heads=1, ff_dim=32,
        dropout=0.0, context_capacity=12, history_reset_keep=2,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(738)
        cached = CausalPolicyModel(spec, config, vocab_size=8).eval()
        full = CausalPolicyModel(spec, config, vocab_size=8).eval()
        # 模拟已经学会使用 ABS 标识，避免零初始化投影掩盖标识变化。
        with torch.no_grad():
            cached.input_encoder.state_reset_proj.weight.fill_(0.031)
        full.load_state_dict(cached.state_dict())
    cache = None
    normalizer = Normalizer(NormalizerConfig())
    normalizer = Normalizer.from_contract({
        **normalizer.normalization_contract, "skill_charge_limits": dict.fromkeys(spec.action_keys, 1),
    })
    context = ContextEncoder(normalizer, schema, layout=schema.state_layout(spec.action_keys))
    states = torch.tensor([[1199 + 3 * i, 1200 + 3 * i, 10000 - 400 * i]
                           for i in range(9)], dtype=torch.float32)
    nulls = torch.zeros_like(states, dtype=torch.bool)
    deltas, resets = raw_state_delta(
        states, nulls,
        torch.cat((torch.zeros_like(states[:1]), states[:-1])),
        torch.cat((torch.ones_like(nulls[:1]), nulls[:-1])),
    )
    with torch.no_grad():
        for cursor in range(9):
            length = history_window_length(
                cursor, config.context_capacity, 2, request_times=states[:cursor, 1].tolist(),
                scene_end_times=[1204.0, 1220.0, 1230.0], current_request_time=float(states[cursor, 1]),
            )
            start = cursor - length
            raw = {
                "history_state_skill_state": torch.zeros((1, length, context.layout.skill_state_dim), dtype=torch.float32),
                "current_state_skill_state": torch.zeros((1, context.layout.skill_state_dim), dtype=torch.float32),
                "history_skill_ids": torch.ones((1, length), dtype=torch.long),
                "history_skill_features": torch.zeros((1, length, 2)),
                "history_state_abs_values": states[start:cursor][None],
                "history_state_delta_values": deltas[start:cursor][None],
                "history_state_null_mask": nulls[start:cursor][None],
                "history_state_delta_reset_mask": resets[start:cursor][None],
                "history_dead_positions": torch.empty((1, 0), dtype=torch.long),
                "history_dead_mask": torch.zeros((1, 0), dtype=torch.bool),
                "history_mask": torch.ones((1, length), dtype=torch.bool),
                "current_state_abs_values": states[cursor:cursor + 1],
                "current_state_delta_values": deltas[cursor:cursor + 1],
                "current_state_null_mask": nulls[cursor:cursor + 1],
                "current_state_delta_reset_mask": resets[cursor:cursor + 1],
                "scene_abs_values": torch.tensor([[[1195, 1204, 9], [1207, 1230, 23], [1213, 1220, 7]]], dtype=torch.float32),
                "scene_types": torch.zeros((1, 3), dtype=torch.int32),
                "scene_mask": torch.ones((1, 3), dtype=torch.bool),
            }
            batch = context.encode(raw)
            actual = cached(batch, kv_cache=cache)
            cache = actual["kv_cache"]
            torch.testing.assert_close(actual["logits"], full(batch)["logits"], rtol=2e-5, atol=2e-5)
            if cursor in (5, 8):
                assert length == 2
                assert cache.prefix_tokens.shape[1] == 6
                torch.testing.assert_close(batch["history_state_vectors"][0, 0, 1], torch.tensor(0.0))
                assert batch["history_state_reset_mask"][0, 0].tolist() == [True, True, False]
                assert batch["scene_vectors"].shape == (1, 2, 3)
                assert batch["scene_types"].shape == (1, 2)
                assert batch["scene_mask"].tolist() == [[True, True]]


@pytest.mark.parametrize("num_kv_heads", (4, 2, 1))
@torch.no_grad()
def test_qk_normalized_kv_reuses_old_keys_once_and_matches_dense_trace(monkeypatch, num_kv_heads):
    """缓存保存已归一化 K，仅归一化新增块；非默认尺度下仍与 dense/trace 一致。"""
    from ccg_kernels.normalization import qk

    torch.manual_seed(823)
    scale = 1.73
    model, dense = _make_model_pair(
        n_heads=4, num_kv_heads=num_kv_heads, qk_norm_scale=scale,
        activation="swiglu",
    )
    cache = None
    calls = []
    original = qk.normalize_qk

    def observe_normalization(query, key, *, scale):
        calls.append((query.shape[2], key.shape[2]))
        normalized = original(query, key, scale=scale)
        epsilon = torch.finfo(query.dtype).eps
        for raw, actual in zip((query, key), normalized):
            expected = raw * scale / (raw.square().mean(-1, keepdim=True) + epsilon).sqrt()
            torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
        return normalized

    monkeypatch.setattr(qk, "normalize_qk", observe_normalization)
    previous_keys = None
    requests = ((0, 0.0, 3), (1, 0.0, 3), (1, 7.0, 1), (2, 0.0, 3))
    with torch.no_grad():
        for history_length, offset, width in requests:
            batch = make_kv_batch(history_length, current_state_offset=offset)
            calls.clear()
            actual = model(batch, kv_cache=cache)
            cache = actual["kv_cache"]
            cached_logits = actual["logits"]
            assert calls == [(width, width)] * model.config.n_layers
            keys = cache.key_cache
            for key in keys:
                assert key.shape[1] == num_kv_heads
                rms = key.square().mean(-1).sqrt()
                torch.testing.assert_close(rms, torch.full_like(rms, scale),
                                           rtol=2e-6, atol=2e-6)
            if previous_keys is not None:
                for old, current in zip(previous_keys, keys):
                    # 旧 K 必须逐位复用；结合新增块调用统计，禁止再次归一化前缀。
                    torch.testing.assert_close(current[:, :, :old.shape[2]], old, rtol=0, atol=0)
            previous_keys = tuple(key.clone() for key in keys)
            trace = dense.trace(batch)
            torch.testing.assert_close(cached_logits, dense(batch)["logits"],
                                       rtol=2e-6, atol=2e-6)
            torch.testing.assert_close(cached_logits, dense.score_hidden(trace.encoded, trace.hidden, batch),
                                       rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize("activation", ("gelu", "swiglu"))
@torch.no_grad()
def test_kv_cache_matches_full_forward_when_history_appends(activation: str):
    model, full_model = _make_model_pair(activation=activation)
    cache = None

    for history_length in (0, 1, 2):
        batch = make_kv_batch(history_length)
        full_logits = full_model(batch)["logits"]
        cached_output = model(batch, kv_cache=cache)
        cache = cached_output["kv_cache"]

        assert all(
            key.shape[1] == model.config.num_kv_heads
            and value.shape[1] == model.config.num_kv_heads
            for key, value in zip(
                cache.key_cache,
                cache.value_cache,
            )
        )

        torch.testing.assert_close(
            cached_output["logits"], full_logits, rtol=1e-5, atol=1e-6
        )

    assert cache.prefix_tokens.shape[1] == 6
    assert cache.key_cache[0].shape[2] == 6
    assert not hasattr(cache, "layer_outputs")


@torch.no_grad()
def test_kv_cache_reuses_each_row_until_its_first_changed_token_or_position():
    """较短行填实补齐区、回缩或重锚时，长行的完整前缀仍应可复用。"""
    from ccg_kernels.causal.encoder import run_causal_encoder
    from ccg_kernels.kv_cache.prefix import encode_with_kv_cache

    model, full = _make_model_pair(activation="swiglu")
    widths = _record_query_widths(model)
    batch = {key: value.repeat_interleave(2, dim=0) for key, value in make_kv_batch(4).items()}
    batch["scene_mask"][1, 1] = False
    batch["history_state_vectors"][1] += 0.5
    cache = None

    def check(short_history, expected_width, *, shift=False):
        nonlocal cache
        batch["history_mask"][1] = torch.arange(4) < short_history
        encoded = model.input_encoder(batch)
        if shift:
            encoded["position_ids"][1, 4] += 5
        widths.clear()
        actual, cache = encode_with_kv_cache(model.encoder, encoded, cache)
        expected = run_causal_encoder(full.encoder, encoded, current_only=True).hidden
        torch.testing.assert_close(actual[:, 0], expected, rtol=1e-5, atol=2e-6)
        assert widths == [expected_width] * model.config.n_layers
        assert cache.prefix_valid.sum(1).tolist() == [10, 1 + 2 * short_history]

    check(1, 11)
    check(2, 3)
    check(3, 3)
    # 短行的第二个状态位于 3，之后的 4 个前缀 token 和最新状态需一起重算。
    batch["history_state_vectors"][1, 1, 0] += 9
    check(3, 5)
    check(3, 4, shift=True)
    check(1, 1)
    check(3, 5)
    check(3, 1)


@torch.no_grad()
def test_kv_cache_keeps_shorter_row_when_the_longest_fight_finishes():
    model, full = _make_model_pair()
    batch = {key: value.repeat_interleave(2, dim=0) for key, value in make_kv_batch(4).items()}
    batch["history_mask"][1, 2:] = False
    following = make_kv_batch(3)
    # 固定存活行的投影输入，避免批量变化导致 GEMM 舍入差异干扰选行判断。
    for key in ("scene_vectors", "history_state_vectors", "history_skill_features"):
        batch[key][1].zero_()
        following[key].zero_()
    previous = model(batch, kv_cache=None)["kv_cache"]
    cache = TransformerKVCache.from_rows([(previous, 1)])

    widths = _record_query_widths(model)
    torch.testing.assert_close(
        model(following, kv_cache=cache)["logits"], full(following)["logits"], rtol=1e-5, atol=2e-6,
    )
    assert widths == [3] * model.config.n_layers


@torch.no_grad()
def test_independent_slots_survive_regrouping_reordering_and_one_fight_reset():
    model, full = _make_model_pair()
    widths = _record_query_widths(model)
    first, second = object(), object()
    cache_rows = {}

    def check(expected_width, *rows):
        trajectories, markers, lengths = zip(*rows, strict=True)
        batch = {key: value.repeat_interleave(len(rows), dim=0) for key, value in make_kv_batch(max(lengths)).items()}
        batch["history_mask"] = torch.arange(max(lengths)) < torch.tensor(lengths)[:, None]
        batch["history_state_vectors"].zero_()
        batch["history_skill_features"].zero_()
        batch["scene_vectors"].zero_()
        batch["scene_vectors"][:, 0, 0] = torch.tensor(markers)
        widths.clear()
        result = model(batch, kv_cache=TransformerKVCache.from_rows([cache_rows.get(key) for key in trajectories]))
        for row, key in enumerate(trajectories):
            cache_rows[key] = (result["kv_cache"], row)
        torch.testing.assert_close(result["logits"], full(batch)["logits"], rtol=1e-5, atol=2e-6)
        assert widths == [expected_width] * model.config.n_layers

    check(11, (first, 1.0, 4))
    check(5, (second, 2.0, 1))
    check(3, (first, 1.0, 5), (second, 2.0, 2))
    check(1, (second, 2.0, 2), (first, 1.0, 5))
    # 新轨迹即使输入相同也要重新计算自己的前缀，另一条轨迹继续复用。
    check(7, (object(), 2.0, 2), (first, 1.0, 5))
    check(1, (second, 2.0, 2))


@torch.no_grad()
def test_kv_cache_keeps_frozen_request_state_before_the_appended_skill():
    """上次最新状态进入历史后仍是同一 token，后续技能不能反向改变该状态。"""
    torch.manual_seed(914)
    model, full_model = _make_model_pair()
    previous = make_kv_batch(0)
    previous["current_state_null_mask"][0, 1] = True
    previous_trace = full_model.trace(previous)
    cache = model(previous, kv_cache=None)["kv_cache"]

    following = make_kv_batch(1, current_state_offset=10.0)
    following["history_state_vectors"][:, 0] = previous["current_state_vectors"]
    following["history_state_null_mask"][:, 0] = previous["current_state_null_mask"]
    following_trace = full_model.trace(following)
    state_position = following_trace.encoded["history_state_positions"][0, 0].item()
    skill_position = following_trace.encoded["history_skill_positions"][0, 0].item()
    assert state_position == previous_trace.encoded["current_state_position"]
    assert skill_position == state_position + 1
    torch.testing.assert_close(
        following_trace.encoded["tokens"][:, state_position],
        previous_trace.encoded["tokens"][:, state_position], atol=0, rtol=0,
    )
    torch.testing.assert_close(
        following_trace.hidden[:, state_position],
        previous_trace.hidden[:, state_position], rtol=1e-5, atol=1e-6,
    )
    result = model(following, kv_cache=cache)
    torch.testing.assert_close(result["logits"], full_model(following)["logits"], rtol=1e-5, atol=1e-6)
    # 新请求和缺失值标记只更新末尾最新状态，不回填已冻结的历史状态。
    following["current_state_vectors"][0, 1] += 20.0
    following["current_state_null_mask"][0, 2] = True
    result = model(following, kv_cache=result["kv_cache"])
    torch.testing.assert_close(result["logits"], full_model(following)["logits"], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(
        result["kv_cache"].prefix_tokens[:, state_position], previous_trace.encoded["tokens"][:, state_position],
        atol=0, rtol=0,
    )


@torch.no_grad()
def test_kv_cache_recomputes_current_state_without_rebuilding_prefix():
    model, full_model = _make_model_pair()
    prefix_batch = make_kv_batch(2)
    cache = model(prefix_batch, kv_cache=None)["kv_cache"]
    widths = _record_query_widths(model)
    changed_current = make_kv_batch(2, current_state_offset=10.0)
    changed_current["current_state_null_mask"][0, 1] = True

    full_logits = full_model(changed_current)["logits"]
    cached_output = model(changed_current, kv_cache=cache)

    torch.testing.assert_close(
        cached_output["logits"], full_logits, rtol=1e-5, atol=1e-6
    )
    assert widths == [1] * model.config.n_layers
    assert cached_output["kv_cache"].prefix_tokens.shape[1] == 6


@pytest.mark.parametrize("precision", ("float32", "bf16"))
@torch.no_grad()
def test_kv_hyper_connections_match_dense_for_prefix_append_current_and_rebuild(precision):
    """训练后的非均匀四路混合在构建、追加、当前重算及失效重建中保持一致。"""
    model, full_model = _make_model_pair(activation="swiglu")
    with torch.no_grad():
        for index, module in enumerate(model.encoder.residual_mix):
            module.scale.copy_(torch.tensor([0.4, -0.3, 0.6]))
            module.base.add_(torch.linspace(-0.7, 0.5, 24) * (index + 1))
    full_model.load_state_dict(model.state_dict())
    cache = None
    widths = _record_query_widths(model)
    requests = [(0, 0.0, False, 3), (1, 0.0, False, 3), (1, 10.0, False, 1),
                (2, 0.0, False, 3), (2, 0.0, True, 7)]
    tolerance = 0.01 if precision == "bf16" else 2e-6
    for history_length, current_offset, rebuild, width in requests:
        batch = make_kv_batch(history_length, current_state_offset=current_offset)
        if rebuild:
            batch["scene_vectors"][0, 0, 0] += 7.0
        widths.clear()
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=precision == "bf16"):
            result = model(batch, kv_cache=cache)
            cache = result["kv_cache"]
            actual = result["logits"]
            expected = full_model(batch)["logits"]
            trace = full_model.trace(batch)
            traced = full_model.score_hidden(trace.encoded, trace.hidden, batch)
        torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
        torch.testing.assert_close(actual, traced, rtol=tolerance, atol=tolerance)
        assert widths == [width] * model.config.n_layers


def test_kv_cache_handles_empty_prefix_then_append_reuse_and_rebuild():
    """空前缀可追加历史；只改当前状态复用缓存，历史改动则重建。"""
    model, full_model = _make_model_pair(activation="swiglu")
    cache = None
    widths = _record_query_widths(model)
    requests = ((0, 0.0, False, 1), (1, 0.0, False, 3),
                (1, 10.0, False, 1), (1, 10.0, True, 2))
    with torch.no_grad():
        for history_length, current_offset, changed_history, width in requests:
            batch = make_kv_batch(
                history_length, current_state_offset=current_offset,
                changed_history=changed_history,
            )
            for key in ("scene_vectors", "scene_types", "scene_mask"):
                batch[key] = batch[key][:, :0]
            widths.clear()
            result = model(batch, kv_cache=cache)
            torch.testing.assert_close(result["logits"], full_model(batch)["logits"], rtol=1e-5, atol=1e-6)
            cache = result["kv_cache"]
            assert cache.prefix_tokens.shape[1] == 2 * history_length
            assert all(key.shape[2] == 2 * history_length for key in cache.key_cache)
            assert widths == [width] * model.config.n_layers


@pytest.mark.parametrize(
    "changed_field",
    (
        "history_state_vectors",
        "history_state_null_mask",
        "history_mask",
        "scene_vectors",
        "scene_mask",
        "sliding_history",
    ),
)
@torch.no_grad()
def test_kv_cache_rebuilds_for_state_masks_and_sliding_window(changed_field: str):
    """历史状态、逻辑位置或固定窗口改变时，不沿用旧前缀。"""
    model, full_model = _make_model_pair()
    cache = model(make_kv_batch(2), kv_cache=None)["kv_cache"]
    changed_batch = make_kv_batch(2)
    if changed_field == "sliding_history":
        for key in ("history_skill_features", "history_state_vectors"):
            changed_batch[key][:, 0] = changed_batch[key][:, 1].clone()
            changed_batch[key][:, 1] += 10.0
    elif changed_field in ("history_state_vectors", "scene_vectors"):
        changed_batch[changed_field][0, 0, 0] += 10.0
    elif changed_field == "history_state_null_mask":
        changed_batch[changed_field][0, 0, 0] = True
    else:
        changed_batch[changed_field][0, 0] = False

    full_logits = full_model(changed_batch)["logits"]
    cached_output = model(changed_batch, kv_cache=cache)

    torch.testing.assert_close(
        cached_output["logits"], full_logits, rtol=1e-5, atol=1e-6,
    )
    encoded = model.input_encoder(changed_batch)
    torch.testing.assert_close(cached_output["kv_cache"].prefix_valid, encoded["prefix_valid"])
    torch.testing.assert_close(
        cached_output["kv_cache"].prefix_position_ids, encoded["position_ids"][:, :6],
    )


@torch.no_grad()
def test_kv_cache_rebuilds_when_history_is_not_an_append():
    model, full_model = _make_model_pair()
    cache = model(make_kv_batch(2), kv_cache=None)["kv_cache"]
    changed_history = make_kv_batch(2, changed_history=True)

    full_logits = full_model(changed_history)["logits"]
    cached_output = model(changed_history, kv_cache=cache)

    torch.testing.assert_close(
        cached_output["logits"], full_logits, rtol=1e-5, atol=1e-6
    )
    assert cached_output["kv_cache"].prefix_tokens.shape[1] == 6


def test_kv_cache_requires_eval_without_gradients_and_does_not_add_checkpoint_parameters():
    model = make_kv_model()
    state_keys = set(model.state_dict())
    model.train()
    batch = make_kv_batch(1)
    assert "kv_cache" not in model(batch, kv_cache=None)
    model.eval()
    result = model(batch, kv_cache=None)
    result["logits"].square().sum().backward()
    assert "kv_cache" not in result
    assert all(parameter.grad is not None for parameter in model.encoder.parameters())
    with torch.no_grad():
        cache = model(batch, kv_cache=None)["kv_cache"]
        assert isinstance(cache, TransformerKVCache)
        assert "kv_cache" not in model(batch)
        dense = dict(batch, decision_rows=torch.tensor([0]), decision_offsets=torch.tensor([2]))
        dense_result = model(dense, kv_cache=cache)
        assert "kv_cache" not in dense_result
        torch.testing.assert_close(dense_result["logits"], model(dense)["logits"])
    assert set(model.state_dict()) == state_keys


def test_kv_cache_attention_routes_through_sdpa(monkeypatch):
    """KV-cache 前缀追加与最新状态注意力经过标准 SDPA 入口。"""
    calls: list[tuple[tuple, dict]] = []
    original = torch.nn.functional.scaled_dot_product_attention

    def counting(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(
        torch.nn.functional,
        "scaled_dot_product_attention",
        counting,
    )
    model, full_model = _make_model_pair()
    batch = make_kv_batch(2)

    with torch.no_grad():
        cached_output = model(batch, kv_cache=None)
        full_logits = full_model(batch)["logits"]

    assert calls
    torch.testing.assert_close(
        cached_output["logits"], full_logits, rtol=1e-5, atol=1e-6
    )


def test_kv_cache_matches_under_explicit_sdpa_backends():
    """CUDA 上限定 memory-efficient/flash backend 时 KV-cache 数值一致。"""
    if not torch.cuda.is_available():
        pytest.skip("SDPA backend selection requires CUDA")

    model, full_model = _make_model_pair()
    model.to("cuda")
    full_model.to("cuda")
    batch = {
        key: value.to("cuda") if isinstance(value, torch.Tensor) else value
        for key, value in make_kv_batch(2).items()
    }

    with torch.no_grad():
        full_logits = full_model(batch)["logits"]
        default_logits = model(batch, kv_cache=None)["logits"]
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION):
            efficient_logits = model(batch, kv_cache=None)["logits"]
        try:
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
                flash_logits = model(batch, kv_cache=None)["logits"]
        except RuntimeError:
            flash_logits = None
        cudnn_backend = getattr(torch.nn.attention.SDPBackend, "CUDNN_ATTENTION", None)
        cudnn_logits = None
        if cudnn_backend is not None:
            try:
                with torch.nn.attention.sdpa_kernel(cudnn_backend):
                    cudnn_logits = model(batch, kv_cache=None)["logits"]
            except RuntimeError:
                cudnn_logits = None

    # 跨 SDPA backend（MHA 内部调度 vs KV-cache 手写入口）存在 kernel 级
    # 浮点差异，这里验证的是 backend 可用且数值合理，而非逐位一致。
    torch.testing.assert_close(
        default_logits, full_logits, rtol=1e-3, atol=1e-4
    )
    torch.testing.assert_close(
        efficient_logits, full_logits, rtol=1e-3, atol=1e-4
    )
    if flash_logits is not None:
        torch.testing.assert_close(flash_logits, full_logits, rtol=1e-3, atol=1e-4)
    if cudnn_logits is not None:
        torch.testing.assert_close(cudnn_logits, full_logits, rtol=1e-3, atol=1e-4)


def test_causal_attention_zeroes_fully_blocked_rows():
    """全屏蔽 query 行输出必须为 0，不能是 NaN。"""
    from ccg_kernels.attention.attention_utils import split_heads
    from ccg_kernels.attention.attention_variants import run_head_attention

    model = make_kv_model()
    layer = model.encoder.layers[0]
    attention = layer.self_attn
    d_model = model.config.d_model
    query = torch.randn(1, 3, d_model)
    current_key = torch.randn(1, 3, d_model)
    current_value = torch.randn(1, 3, d_model)
    prefix_key = split_heads(
        torch.randn(1, 2, d_model),
        attention.num_heads,
    )
    prefix_value = split_heads(
        torch.randn(1, 2, d_model),
        attention.num_heads,
    )
    # 前缀与当前块全部无效：每个 query 行都被完全屏蔽。
    fully_blocked_output, _ = run_head_attention(
        layer,
        split_heads(query, attention.num_heads),
        torch.cat((prefix_key, split_heads(current_key, attention.num_heads)), dim=2),
        torch.cat((prefix_value, split_heads(current_value, attention.num_heads)), dim=2),
        key_valid=torch.zeros((1, 5), dtype=torch.bool),
        causal=False,
        collect_attention=False,
    )
    assert torch.isfinite(fully_blocked_output).all()
    torch.testing.assert_close(
        fully_blocked_output,
        torch.zeros_like(fully_blocked_output),
    )
    # 全有效对照：输出有限且非零，路径本身正常。
    valid_output, _ = run_head_attention(
        layer,
        split_heads(query, attention.num_heads),
        torch.cat((prefix_key, split_heads(current_key, attention.num_heads)), dim=2),
        torch.cat((prefix_value, split_heads(current_value, attention.num_heads)), dim=2),
        key_valid=torch.ones((1, 5), dtype=torch.bool),
        causal=False,
        collect_attention=False,
    )
    assert torch.isfinite(valid_output).all()
    assert bool((valid_output != 0.0).any())
