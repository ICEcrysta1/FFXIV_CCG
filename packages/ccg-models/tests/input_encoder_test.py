"""技能、状态和场景的投影、交错布局与 FP32 输入精度。"""

from __future__ import annotations

import copy

import pytest
from ccg_config.policy import ModelConfig
from ccg_contracts.data_spec import DataSpec
from ccg_kernels.pytorch.backend import nn, torch
from ccg_kernels.pytorch.execution import autocast_context, move_batch
from ccg_models import input_encoder
from ccg_models.input_encoder import (
    ROLE_DEAD,
    ROLE_SCENE,
    ROLE_SKILL,
    ROLE_STATE,
    CausalInputEncoder,
)
from ccg_models.model import CausalPolicyModel
from ccg_models.precision import set_parameter_dtype

from tests._model_fixtures import (
    make_batch,
    make_data_spec,
    make_encoder_spec,
)


def _model(*, full_attention_residuals=False, context_capacity=12):
    spec = make_data_spec(num_scene_types=2)
    config = ModelConfig(d_model=8, n_heads=2, num_kv_heads=1, n_layers=2,
                         ff_dim=16, dropout=0.0, context_capacity=context_capacity,
                         history_reset_keep=min(8, (context_capacity - 1) // 2),
                         full_attention_residuals=full_attention_residuals)
    return CausalPolicyModel(spec, config, vocab_size=3).eval()


@pytest.mark.parametrize("field", ["current_state_null_mask", "history_state_null_mask", "history_dead_positions", "history_dead_mask"])
@pytest.mark.parametrize("entrypoint", ["model", "input_encoder", "embed_history"])
def test_model_requires_explicit_state_null_masks(field, entrypoint):
    model = _model()
    batch = make_batch(model.data_spec)
    del batch[field]
    encode = {
        "model": model,
        "input_encoder": model.input_encoder,
        "embed_history": model.input_encoder.embed_history,
    }[entrypoint]
    with pytest.raises(ValueError, match=f"missing model input: {field}"):
        encode(batch)


@pytest.mark.parametrize("changed_field", ["history_skill_ids", "history_skill_features",
                                         "history_state_vectors", "history_state_null_mask"])
def test_skill_and_state_inputs_do_not_cross_before_attention(changed_field):
    torch.manual_seed(911)
    model = _model()
    batch = make_batch(model.data_spec)
    original = model.input_encoder.embed_history(batch)
    changed = dict(batch)
    if changed_field == "history_skill_ids":
        changed[changed_field] = torch.full_like(batch[changed_field], 2)
    elif changed_field.endswith("null_mask"):
        changed[changed_field] = ~batch[changed_field]
    else:
        changed[changed_field] = torch.randn_like(batch[changed_field])
    updated = model.input_encoder.embed_history(changed)
    modified_kind = "skill" if changed_field.startswith("history_skill") else "state"
    fixed_kind = "state" if modified_kind == "skill" else "skill"
    torch.testing.assert_close(original[fixed_kind], updated[fixed_kind], atol=0, rtol=0)
    assert not torch.allclose(original[modified_kind], updated[modified_kind])


def test_current_and_history_state_share_encoder_and_role():
    torch.manual_seed(912)
    model = _model()
    batch = make_batch(model.data_spec, batch_size=2)
    batch["history_state_vectors"] = torch.randn_like(batch["history_state_vectors"])
    batch["history_state_null_mask"] = torch.tensor([[[True, False, True, False], [False, True, False, True]],
                                                     [[False, False, True, True], [True, True, False, False]]])
    batch["current_state_vectors"] = batch["history_state_vectors"][:, -1].clone()
    batch["current_state_null_mask"] = batch["history_state_null_mask"][:, -1].clone()
    encoded = model.input_encoder(batch)
    last_history_state = encoded["history_state_positions"][0, -1].item()
    current = encoded["current_state_position"]
    # 历史与当前的 GEMM 批大小不同；先按相同形状验证共享投影，再使用既有 FP32 容差。
    projected = model.input_encoder._embed_state(batch["history_state_vectors"][:, -1],
                                                batch["history_state_null_mask"][:, -1],
                                                batch["history_state_reset_mask"][:, -1])
    current_projected = model.input_encoder._embed_state(batch["current_state_vectors"],
                                                        batch["current_state_null_mask"],
                                                        batch["current_state_reset_mask"])
    torch.testing.assert_close(projected, current_projected, atol=0, rtol=0)
    torch.testing.assert_close(encoded["tokens"][:, last_history_state], encoded["tokens"][:, current])
    assert encoded["role_ids"][:, last_history_state].tolist() == [ROLE_STATE] * 2
    assert encoded["role_ids"][:, current].tolist() == [ROLE_STATE] * 2
    assert model.input_encoder.state_null_proj.bias is None
    assert not hasattr(model.input_encoder, "segment_embed")
    assert "segment_ids" not in encoded


def test_availability_uses_shared_state_projection_without_auxiliary_columns():
    model = _model()
    spec = model.data_spec
    assert model.input_encoder.state_proj.in_features == spec.state_dim
    assert model.input_encoder.state_null_proj.in_features == spec.base_state_dim
    assert model.input_encoder.state_reset_proj.in_features == spec.base_state_dim
    batch = make_batch(spec)
    original = model.input_encoder.embed_history(batch)
    changed = {**batch, "history_state_vectors": batch["history_state_vectors"].clone()}
    changed["history_state_vectors"][..., spec.base_state_dim:] = 1
    updated = model.input_encoder.embed_history(changed)
    assert not torch.equal(original["state"], updated["state"])
    torch.testing.assert_close(original["skill"], updated["skill"], atol=0, rtol=0)


@pytest.mark.parametrize("full_attention_residuals", [False, True])
@pytest.mark.parametrize("changed_field", ["history_skill_ids", "history_skill_features"])
def test_skill_cannot_change_its_preceding_request_state(full_attention_residuals, changed_field):
    torch.manual_seed(913)
    model = _model(full_attention_residuals=full_attention_residuals)
    batch = make_batch(model.data_spec)
    original = model.trace(batch)
    changed = dict(batch)
    changed[changed_field] = batch[changed_field].clone()
    if changed_field == "history_skill_ids":
        changed[changed_field][:, 0] = 2
    else:
        changed[changed_field][:, 0] = torch.tensor([3.0, -4.0])
    updated = model.trace(changed)
    skill_position = original.encoded["history_skill_positions"][0, 0].item()
    state_position = original.encoded["history_state_positions"][0, 0].item()
    assert skill_position == state_position + 1
    torch.testing.assert_close(original.hidden[:, :skill_position], updated.hidden[:, :skill_position], atol=0, rtol=0)
    assert not torch.allclose(original.hidden[:, skill_position], updated.hidden[:, skill_position])


@pytest.mark.parametrize("full_attention_residuals", [False, True])
def test_request_state_is_visible_to_its_skill_and_later_tokens(full_attention_residuals):
    torch.manual_seed(914)
    model = _model(full_attention_residuals=full_attention_residuals)
    batch = make_batch(model.data_spec)
    original = model.trace(batch)
    changed = dict(batch)
    changed["history_state_vectors"] = batch["history_state_vectors"].clone()
    changed["history_state_vectors"][:, 0, :model.data_spec.base_state_dim] = torch.tensor([3.0, -4.0, 5.0, 2.0])
    updated = model.trace(changed)
    state_position = original.encoded["history_state_positions"][0, 0].item()
    skill_position = original.encoded["history_skill_positions"][0, 0].item()
    torch.testing.assert_close(original.hidden[:, :state_position], updated.hidden[:, :state_position], atol=0, rtol=0)
    assert not torch.allclose(original.hidden[:, state_position], updated.hidden[:, state_position])
    assert not torch.allclose(original.hidden[:, skill_position], updated.hidden[:, skill_position])
    assert not torch.allclose(original.hidden[:, -1], updated.hidden[:, -1])


def test_interleaved_layout_keeps_action_positions_and_excludes_padding_from_rope():
    model = _model()
    batch = make_batch(model.data_spec, batch_size=2, scene_length=3, history_length=3)
    batch["scene_mask"] = torch.tensor([[True, False, True], [True, True, True]])
    batch["history_mask"] = torch.tensor([[False, True, False], [True, True, False]])
    encoded = model.input_encoder(batch)
    assert encoded["tokens"].shape == (2, 10, 8)
    assert encoded["prefix_length"] == encoded["current_state_position"] == 9
    assert encoded["current_state_positions"].tolist() == [9, 9]
    assert encoded["history_skill_positions"].tolist() == [[0, 3, 0], [4, 6, 0]]
    assert encoded["history_state_positions"].tolist() == [[0, 2, 0], [3, 5, 0]]
    assert encoded["role_ids"].tolist() == [
        [ROLE_SCENE] * 2 + [ROLE_STATE, ROLE_SKILL] + [ROLE_SCENE] * 5 + [ROLE_STATE],
        [ROLE_SCENE] * 3 + [ROLE_STATE, ROLE_SKILL] * 2 + [ROLE_SCENE] * 2 + [ROLE_STATE],
    ]
    assert encoded["position_ids"].tolist() == [[0, 1, 2, 3, 0, 0, 0, 0, 0, 4],
                                                [0, 1, 2, 3, 4, 5, 6, 0, 0, 7]]
    assert encoded["valid"].tolist() == [[True, True, True, True, False, False, False, False, False, True],
                                        [True, True, True, True, True, True, True, False, False, True]]


@pytest.mark.parametrize("history_length", [300, 384])
def test_shared_capacity_counts_scene_state_and_action_tokens(history_length):
    capacity = 4 + 2 * history_length + 1
    model = _model(context_capacity=capacity)
    batch = make_batch(model.data_spec, history_length=history_length, scene_length=4)
    encoded = model.input_encoder(batch)
    assert model.config.context_capacity == capacity
    assert encoded["tokens"].shape[1] == capacity
    excessive = make_batch(model.data_spec, history_length=history_length + 1, scene_length=4)
    with pytest.raises(ValueError, match="model.context_capacity"):
        model.input_encoder(excessive)


@pytest.mark.parametrize("scene_length,history_length", [(7, 0), (1, 3), (3, 2)])
def test_shared_budget_accepts_different_scene_history_allocations(scene_length, history_length):
    model = _model(context_capacity=8)
    batch = make_batch(model.data_spec, scene_length=scene_length, history_length=history_length)
    encoded = model.input_encoder(batch)
    assert encoded["tokens"].shape == (1, 8, 8)
    assert encoded["valid"].all()
    assert encoded["position_ids"].tolist() == [list(range(8))]


def test_current_state_is_included_in_scene_only_budget():
    model = _model(context_capacity=5)
    encoded = model.input_encoder(make_batch(model.data_spec, scene_length=4, history_length=0))
    assert encoded["tokens"].shape[1] == 5
    with pytest.raises(ValueError, match="model.context_capacity"):
        model.input_encoder(make_batch(model.data_spec, scene_length=5, history_length=0))


def test_complementary_batch_padding_is_compacted_within_shared_budget():
    torch.manual_seed(915)
    model = _model(context_capacity=8)
    batch = make_batch(model.data_spec, batch_size=2, scene_length=7, history_length=3)
    batch["scene_vectors"].normal_()
    batch["history_state_vectors"].normal_()
    batch["history_skill_features"].normal_()
    batch["scene_mask"][1, 1:] = False
    batch["history_mask"][0] = False
    encoded = model.input_encoder(batch)
    assert encoded["tokens"].shape == (2, 8, 8)
    assert encoded["valid"].all()
    assert encoded["current_state_positions"].tolist() == [7, 7]
    assert encoded["history_state_positions"][1].tolist() == [1, 3, 5]
    assert encoded["history_skill_positions"][1].tolist() == [2, 4, 6]
    batch_logits = model(batch)["logits"]
    for row, (scene_length, history_length) in enumerate(((7, 0), (1, 3))):
        single = {}
        for key, value in batch.items():
            if not isinstance(value, torch.Tensor):
                continue
            value = value[row:row + 1]
            if key.startswith("scene_"):
                value = value[:, :scene_length]
            elif key.startswith("history_"):
                value = value[:, :history_length]
            single[key] = value
        standalone = model.input_encoder(single)
        torch.testing.assert_close(encoded["tokens"][row:row + 1], standalone["tokens"])
        torch.testing.assert_close(batch_logits[row:row + 1], model(single)["logits"], atol=2e-6, rtol=2e-6)

    # 补齐内容不参与散射求和，即使非有限值也不能污染有效 token。
    batch["scene_vectors"][1, 1:] = float("nan")
    batch["history_state_vectors"][0] = float("nan")
    batch["history_skill_features"][0] = float("nan")
    masked = model.input_encoder(batch)
    torch.testing.assert_close(masked["tokens"], encoded["tokens"], atol=0, rtol=0)


@pytest.mark.parametrize("full_attention_residuals", [False, True])
def test_packed_shared_budget_matches_full_forward_with_kv_cache(full_attention_residuals):
    torch.manual_seed(916)
    model = _model(context_capacity=8, full_attention_residuals=full_attention_residuals)
    batch = make_batch(model.data_spec, batch_size=2, scene_length=7, history_length=3)
    batch["scene_mask"][1, 1:] = False
    batch["history_mask"][0] = False
    model.enable_kv_cache(True)
    for offset in (0.0, 0.2):
        batch["current_state_vectors"].fill_(offset)
        expected = model.trace(batch)
        expected_logits = model.score_hidden(expected.encoded, expected.hidden, batch)
        actual = model(batch)["logits"]
        torch.testing.assert_close(actual, expected_logits, atol=2e-6, rtol=2e-6)
        assert model._kv_cache.prefix_tokens.shape[1] == 7


@pytest.mark.parametrize("history_length", [0, 2])
def test_empty_or_fully_masked_history_keeps_only_current_state_visible(history_length):
    model = _model()
    batch = make_batch(model.data_spec, scene_length=2, history_length=history_length)
    batch["scene_mask"].zero_()
    batch["history_mask"].zero_()
    encoded = model.input_encoder(batch)
    assert encoded["position_ids"].count_nonzero().item() == 0
    assert encoded["valid"].sum().item() == 1
    assert encoded["history_skill_positions"].shape == (1, history_length)
    with torch.no_grad():
        assert torch.isfinite(model(batch)["logits"]).all()


def test_death_tokens_preserve_action_pairs_and_stable_boundary_order():
    model = _model()
    batch = make_batch(model.data_spec)
    batch["history_dead_positions"] = torch.tensor([[0, 1, 1, 2]])
    batch["history_dead_mask"] = torch.ones((1, 4), dtype=torch.bool)
    encoded = model.input_encoder(batch)
    assert encoded["role_ids"].tolist() == [[
        ROLE_SCENE, ROLE_DEAD, ROLE_STATE, ROLE_SKILL,
        ROLE_DEAD, ROLE_DEAD, ROLE_STATE, ROLE_SKILL, ROLE_DEAD, ROLE_STATE,
    ]]
    assert encoded["history_state_positions"].tolist() == [[2, 6]]
    assert encoded["history_skill_positions"].tolist() == [[3, 7]]
    assert encoded["history_dead_positions"].tolist() == [[1, 4, 5, 8]]
    assert encoded["position_ids"].tolist() == [list(range(10))]
    assert model(batch)["logits"].shape == (1, model.data_spec.num_actions)


def test_multiple_deaths_without_any_action_have_independent_tokens():
    model = _model()
    batch = make_batch(model.data_spec, scene_length=0, history_length=0)
    batch["history_dead_positions"] = torch.tensor([[0, 0]])
    batch["history_dead_mask"] = torch.ones((1, 2), dtype=torch.bool)
    encoded = model.input_encoder(batch)
    assert encoded["role_ids"].tolist() == [[ROLE_DEAD, ROLE_DEAD, ROLE_STATE]]
    assert encoded["position_ids"].tolist() == [[0, 1, 2]]
    assert encoded["valid"].all()
    assert encoded["history_skill_positions"].shape == (1, 0)
    model(batch)["logits"].square().sum().backward()
    assert torch.count_nonzero(model.input_encoder.dead_embed.weight.grad) > 0


@pytest.mark.parametrize("positions", [[-1], [3], [1, 0]])
def test_invalid_death_boundaries_are_rejected(positions):
    model = _model()
    batch = make_batch(model.data_spec)
    batch["history_dead_positions"] = torch.tensor([positions])
    batch["history_dead_mask"] = torch.ones((1, len(positions)), dtype=torch.bool)
    with pytest.raises(ValueError, match="history dead positions"):
        model(batch)


def test_death_tokens_count_towards_capacity_and_ignore_padded_boundaries():
    model = _model(context_capacity=8)
    batch = make_batch(model.data_spec)
    batch["history_dead_positions"] = torch.tensor([[0, 2, -100]])
    batch["history_dead_mask"] = torch.tensor([[True, True, False]])
    encoded = model.input_encoder(batch)
    assert encoded["valid"].sum() == 8
    batch["history_dead_positions"][0, 2] = 2
    batch["history_dead_mask"].fill_(True)
    with pytest.raises(ValueError, match="context_capacity"):
        model(batch)


@pytest.mark.parametrize("full_attention_residuals", [False, True])
def test_death_embedding_only_affects_its_token_and_later_context(full_attention_residuals):
    model = _model(full_attention_residuals=full_attention_residuals)
    batch = make_batch(model.data_spec)
    batch["history_dead_positions"] = torch.tensor([[1]])
    batch["history_dead_mask"] = torch.ones((1, 1), dtype=torch.bool)
    original = model.trace(batch)
    with torch.no_grad():
        model.input_encoder.dead_embed.weight.add_(torch.arange(model.config.d_model))
    changed = model.trace(batch)
    position = original.encoded["history_dead_positions"][0, 0]
    torch.testing.assert_close(original.hidden[:, :position], changed.hidden[:, :position], atol=0, rtol=0)
    assert not torch.allclose(original.hidden[:, position:], changed.hidden[:, position:])
    assert not torch.allclose(model.score_hidden(original.encoded, original.hidden, batch),
                              model.score_hidden(changed.encoded, changed.hidden, batch))


@pytest.mark.parametrize("full_attention_residuals", [False, True])
def test_death_prefix_append_and_insertion_match_uncached_forward(full_attention_residuals):
    model = _model(full_attention_residuals=full_attention_residuals)
    batch = make_batch(model.data_spec)
    model.enable_kv_cache(True)
    for positions in ([], [2], [2, 2], [0, 1, 2]):
        batch["history_dead_positions"] = torch.tensor([positions], dtype=torch.long)
        batch["history_dead_mask"] = torch.ones((1, len(positions)), dtype=torch.bool)
        trace = model.trace(batch)
        expected = model.score_hidden(trace.encoded, trace.hidden, batch)
        actual = model(batch)["logits"]
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)


def test_death_padding_and_action_padding_match_standalone_samples():
    model = _model(context_capacity=9)
    batch = make_batch(model.data_spec, batch_size=2, history_length=3, scene_length=2)
    batch["scene_mask"] = torch.tensor([[True, False], [True, True]])
    batch["history_mask"] = torch.tensor([[False, True, False], [True, True, False]])
    batch["history_dead_positions"] = torch.tensor([[1, -100], [0, 2]])
    batch["history_dead_mask"] = torch.tensor([[True, False], [True, True]])
    logits = model(batch)["logits"]
    for row in range(2):
        single = {key: value[row:row + 1] for key, value in batch.items() if isinstance(value, torch.Tensor)}
        torch.testing.assert_close(logits[row:row + 1], model(single)["logits"], atol=2e-6, rtol=2e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 验证死亡 token 的 BF16 主干路径")
@pytest.mark.parametrize("full_attention_residuals", [False, True])
def test_death_bf16_cuda_preserves_fp32_embedding_gradients_and_cached_logits(full_attention_residuals):
    model = _model(full_attention_residuals=full_attention_residuals).cuda().train()
    set_parameter_dtype(model, torch.bfloat16)
    batch = make_batch(model.data_spec)
    batch["history_dead_positions"] = torch.tensor([[0, 1, 1, 2]])
    batch["history_dead_mask"] = torch.ones((1, 4), dtype=torch.bool)
    batch = {key: value.cuda() if isinstance(value, torch.Tensor) else value for key, value in batch.items()}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        encoded = model.input_encoder(batch)
        logits = model(batch)["logits"]
        loss = logits.float().square().sum()
    loss.backward()
    weight = model.input_encoder.dead_embed.weight
    assert encoded["tokens"].dtype == weight.dtype == weight.grad.dtype == torch.float32
    assert torch.isfinite(weight.grad).all() and torch.count_nonzero(weight.grad) > 0
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        expected = model(batch)["logits"]
        model.enable_kv_cache(True)
        actual = model(batch)["logits"]
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)


def _encoder():
    torch.manual_seed(61)
    return CausalInputEncoder(
        make_data_spec(num_scene_types=2),
        ModelConfig(d_model=8, n_layers=1, n_heads=2, ff_dim=16, dropout=0.0),
        vocab_size=3,
    )


def _dense_batch(*, scene_length=2, history_length=2, dtype=torch.float32):
    spec = make_data_spec(num_scene_types=2)
    batch = make_batch(
        spec, batch_size=2,
        history_length=history_length, scene_length=scene_length, dtype=dtype)
    batch['scene_vectors'] = torch.arange(2 * scene_length * 4, dtype=dtype).reshape(
        2, scene_length, 4) / 7 - 0.3
    batch['history_state_vectors'] = torch.arange(2 * history_length * 4, dtype=dtype).reshape(
        2, history_length, 4) / 5 - 0.2
    batch['history_skill_features'] = torch.arange(2 * history_length * 2, dtype=dtype).reshape(
        2, history_length, 2) / 3 - 0.1
    batch['current_state_vectors'] = torch.tensor(
        [[0.2, -0.5, 0.8, 1.2], [-0.3, 0.4, 0.1, 0.9]], dtype=dtype)
    batch['history_state_vectors'] = torch.cat((batch['history_state_vectors'], torch.zeros((2, history_length, spec.state_dim - spec.base_state_dim), dtype=dtype)), dim=-1)
    batch['current_state_vectors'] = torch.cat((batch['current_state_vectors'], torch.zeros((2, spec.state_dim - spec.base_state_dim), dtype=dtype)), dim=-1)
    batch['current_state_null_mask'] = torch.tensor(
        [[True, False, False, False], [False, True, False, False]])
    if scene_length == 2:
        batch['scene_types'] = torch.tensor([[0, 1], [0, 1]])
        batch['scene_mask'] = torch.tensor([[True, False], [False, True]])
    if history_length == 2:
        batch['history_skill_ids'] = torch.tensor([[1, 2], [2, 0]])
        batch['history_mask'] = torch.tensor([[True, True], [True, False]])
        batch['history_state_null_mask'][0, 0, 2] = True
        # compact 路径正式补齐的无效历史为 0 + 全缺失标记。
        batch['history_skill_features'][1, 1] = 0
        batch['history_state_vectors'][1, 1] = 0
        batch['history_state_null_mask'][1, 1] = True
    return batch


def test_input_rms_is_applied_once_after_content_and_role():
    encoder = _encoder()
    batch = _dense_batch()
    encoded = encoder(batch)
    # 独立按类型取投影，避免将 scene 先归一化或误选类型也算作正确。
    scene = torch.stack([
        torch.stack([encoder.scene_proj[int(scene_type)](vector)
                     for scene_type, vector in zip(types, vectors)])
        for types, vectors in zip(batch['scene_types'], batch['scene_vectors'])])
    history = encoder.embed_history(batch)
    interleaved = torch.stack((history['state'], history['skill']), dim=2).reshape(2, 4, 8)
    state = encoder.state_proj(batch['current_state_vectors']) + encoder.state_null_proj(
        batch['current_state_null_mask'].float())
    # 独立按有效输入顺序构造预期内容，不让补齐行参与归一化。
    content = torch.zeros_like(encoded['tokens'])
    for row in range(2):
        prefix = torch.cat((scene[row, batch['scene_mask'][row]],
                            interleaved[row, batch['history_mask'][row].repeat_interleave(2)]))
        content[row, :prefix.shape[0]] = prefix
        content[row, -1] = state[row]
    raw = content + encoder.role_embed(encoded['role_ids'])
    expected = raw / (raw.square().mean(dim=-1, keepdim=True) + 1e-5).sqrt()
    assert encoded['tokens'].dtype == torch.float32
    torch.testing.assert_close(encoded['tokens'], expected, atol=1e-6, rtol=1e-6)
    # RMSNorm 不去均值；这个断言会拒绝把统一步骤换成 LayerNorm。
    assert torch.any(encoded['tokens'][encoded['valid']].mean(dim=-1).abs() > 0.1)
    assert not any(isinstance(module, nn.LayerNorm) for module in encoder.modules())
    assert not any('norm' in name for name, _ in encoder.named_parameters())


def test_zero_initialized_reset_projection_receives_gradients():
    encoder = _encoder()
    assert torch.count_nonzero(encoder.state_reset_proj.weight) == 0
    encoded = encoder(_dense_batch())
    (encoded['tokens'] * torch.arange(8, dtype=torch.float32)).sum().backward()
    assert torch.count_nonzero(encoder.state_reset_proj.weight.grad) > 0


@pytest.mark.parametrize('scene_length,history_length', ((0, 0), (0, 2), (2, 0)))
def test_input_rms_handles_empty_scene_and_history(scene_length, history_length):
    encoder = _encoder()
    batch = _dense_batch(scene_length=scene_length, history_length=history_length)
    encoded = encoder(batch)
    assert encoded['tokens'].shape == (2, scene_length + 2 * history_length + 1, 8)
    assert torch.isfinite(encoded['tokens']).all()
    assert encoded['current_state_positions'].tolist() == [scene_length + 2 * history_length] * 2
    assert encoded['valid'][:, -1].all()
    rms = encoded['tokens'][encoded['valid']].square().mean(dim=-1).sqrt()
    torch.testing.assert_close(rms, torch.ones_like(rms), atol=2e-5, rtol=0)


def test_padding_content_cannot_change_valid_token_normalization():
    encoder = _encoder()
    batch = _dense_batch()
    original = encoder(batch)
    changed = copy.deepcopy(batch)
    changed['scene_vectors'][~changed['scene_mask']] = 1e4
    changed['history_state_vectors'][~changed['history_mask']] = -1e4
    changed['history_skill_features'][~changed['history_mask']] = 1e4
    changed['history_skill_ids'][~changed['history_mask']] = 2
    changed['history_state_null_mask'][~changed['history_mask']] = False
    altered = encoder(changed)
    valid = original['valid']
    torch.testing.assert_close(original['tokens'][valid], altered['tokens'][valid], atol=0, rtol=0)
    assert torch.equal(original['valid'], altered['valid'])
    assert torch.equal(original['position_ids'], altered['position_ids'])


def test_zero_content_and_role_have_finite_values_and_gradients():
    encoder = _encoder()
    with torch.no_grad():
        for parameter in encoder.parameters():
            parameter.zero_()
    encoded = encoder(_dense_batch(scene_length=0, history_length=0))
    assert torch.equal(encoded['tokens'], torch.zeros_like(encoded['tokens']))
    weights = torch.linspace(-0.7, 1.3, 8, dtype=torch.float32)
    (encoded['tokens'] * weights).sum().backward()
    for parameter in (encoder.state_proj.weight, encoder.state_proj.bias, encoder.role_embed.weight):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) > 0


@pytest.mark.parametrize('precision', ('float32', 'bf16'))
def test_input_rms_backpropagates_to_all_sources_and_preserves_padding_embedding(precision):
    if precision == 'bf16' and (
            not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        pytest.skip('CUDA BF16 is unavailable')
    device = torch.device('cuda' if precision == 'bf16' else 'cpu')
    encoder = _encoder().to(device=device)
    batch = _dense_batch(dtype=torch.float32)
    batch['history_dead_positions'] = torch.zeros((2, 1), dtype=torch.long)
    batch['history_dead_mask'] = torch.ones((2, 1), dtype=torch.bool)
    batch = move_batch(batch, device)
    with autocast_context(device, 'bf16' if precision == 'bf16' else 'float32'):
        encoded = encoder(batch)
        weights = torch.linspace(-0.7, 1.3, 8, device=device, dtype=encoded['tokens'].dtype)
        loss = (encoded['tokens'][encoded['valid']] * weights).sum()
    assert torch.isfinite(loss)
    loss.backward()
    for name, parameter in encoder.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert torch.count_nonzero(parameter.grad) > 0, name
    assert torch.count_nonzero(encoder.skill_embed.weight.grad[0]) == 0


def test_all_input_projections_and_tokens_stay_fp32_under_bf16_autocast():
    encoder = _encoder()
    batch = _dense_batch()
    batch['history_dead_positions'] = torch.zeros((2, 1), dtype=torch.long)
    batch['history_dead_mask'] = torch.ones((2, 1), dtype=torch.bool)
    outputs = {}
    projections = {
        'state': encoder.state_proj,
        'null': encoder.state_null_proj,
        'reset': encoder.state_reset_proj,
        'skill': encoder.skill_feat_proj,
        **{f'scene_{index}': projection for index, projection in enumerate(encoder.scene_proj)},
    }
    handles = [projection.register_forward_hook(
        lambda _module, _inputs, result, name=name: outputs.setdefault(name, []).append(result)
    ) for name, projection in projections.items()]
    try:
        with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
            encoded = encoder(batch)
            weights = torch.linspace(-0.7, 1.3, 8)
            loss = (encoded['tokens'][encoded['valid']] * weights).sum()
    finally:
        for handle in handles:
            handle.remove()
    assert outputs.keys() == projections.keys()
    assert all(value.dtype == torch.float32 for values in outputs.values() for value in values)
    assert encoded['tokens'].dtype == torch.float32
    loss.backward()
    for name, parameter in encoder.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert torch.count_nonzero(parameter.grad) > 0, name
    assert torch.count_nonzero(encoder.skill_embed.weight.grad[0]) == 0


@pytest.mark.parametrize('route', ('state', 'skill', 'scene'))
@pytest.mark.parametrize('raw_values,scale', (((8000.0, 8001.0), 10000.0), ((30.0, 30.1), 270.0)))
def test_fp32_input_keeps_differences_that_bf16_would_merge(route, raw_values, scale):
    encoder = _encoder()
    batch = make_batch(make_data_spec(num_scene_types=2), batch_size=2, history_length=1)
    normalized = torch.tensor(raw_values, dtype=torch.float32) / scale
    assert normalized[0].to(torch.bfloat16) == normalized[1].to(torch.bfloat16)
    # 留一个独立角色分量，确保 RMSNorm 以后数值差异也能保留。
    with torch.no_grad():
        for parameter in encoder.parameters():
            parameter.zero_()
        encoder.role_embed.weight[:, 1] = 1
        if route == 'state':
            encoder.state_proj.weight[0, 0] = 1
        elif route == 'skill':
            encoder.skill_feat_proj.weight[0, 0] = 1
        else:
            for projection in encoder.scene_proj:
                projection.weight[0, 0] = 1
    if route == 'state':
        batch['current_state_vectors'][:, 0] = normalized
        position = 3
    elif route == 'skill':
        batch['history_skill_features'][:, 0, 0] = normalized
        position = 2
    else:
        batch['scene_vectors'][:, 0, 0] = normalized
        position = 0
    with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
        encoded = encoder(batch)
    tokens = encoded['tokens'][:, position]
    assert tokens.dtype == torch.float32
    assert not torch.equal(tokens[0], tokens[1])
    # 两个非零分量之比消去 RMSNorm 的共同因子，独立恢复原始数值。
    torch.testing.assert_close(tokens[:, 0] / tokens[:, 1], normalized, atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("full_attention_residuals", [False, True])
def test_state_reset_projection_preserves_common_initialization(monkeypatch, full_attention_residuals):
    spec = DataSpec(
        job_tag="black_mage", num_actions=4, base_state_dim=86, state_dim=(86) + 2 * (4), scene_dim=7,
        skill_feature_dim=18, num_scene_types=4,
        action_keys=("a", "b", "c", "wait"),
        skill_feature_names=tuple(f"skill_{index}" for index in range(18)),
        action_to_vocab_id=(1, 2, 3, 4), action_is_gcd=(True, True, False, False),
    )
    config = ModelConfig(
        n_layers=4, d_model=256, n_heads=4, ff_dim=1024,
        transformer_activation="swiglu", context_capacity=1024,
        full_attention_residuals=full_attention_residuals,
    )
    projection_rng = {}

    def capture_projection_rng(module, name, child):
        if isinstance(module, input_encoder.CausalInputEncoder) and name in {
            "role_embed", "state_reset_proj",
        }:
            projection_rng[name] = torch.random.get_rng_state()

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        hook = nn.modules.module.register_module_module_registration_hook(capture_projection_rng)
        try:
            actual = CausalPolicyModel(spec, config, vocab_size=10)
        finally:
            hook.remove()
        actual_rng = torch.random.get_rng_state()
        # 投影构造不能消耗随机数；参考模型在公共权重初始化前移除该投影。
        torch.testing.assert_close(
            projection_rng["role_embed"], projection_rng["state_reset_proj"], rtol=0, atol=0,
        )
        initialize_input_encoder = input_encoder.CausalInputEncoder.__init__

        def initialize_without_reset(self, *args, **kwargs):
            initialize_input_encoder(self, *args, **kwargs)
            del self.state_reset_proj

        monkeypatch.setattr(input_encoder.CausalInputEncoder, "__init__", initialize_without_reset)
        torch.random.default_generator.manual_seed(42)
        without_reset_projection = CausalPolicyModel(spec, config, vocab_size=10)
        expected_rng = torch.random.get_rng_state()

    reset_name = "input_encoder.state_reset_proj.weight"
    actual_parameters = dict(actual.named_parameters())
    reference_parameters = dict(without_reset_projection.named_parameters())
    assert actual_parameters.keys() - reference_parameters.keys() == {reset_name}
    assert reference_parameters.keys() - actual_parameters.keys() == set()
    assert torch.count_nonzero(actual_parameters[reset_name]) == 0
    for name, expected in reference_parameters.items():
        torch.testing.assert_close(actual_parameters[name], expected, rtol=0, atol=0, msg=name)
    torch.testing.assert_close(actual_rng, expected_rng, rtol=0, atol=0)


def test_input_encoder_handles_null_state_and_rejects_bad_shapes():
    spec = make_encoder_spec()
    encoder = CausalInputEncoder(
        spec,
        ModelConfig(d_model=8, n_layers=1, n_heads=2, ff_dim=16),
        vocab_size=4,
    )
    assert encoder._embed_state(
        torch.zeros((1, spec.state_dim)),
        torch.ones((1, spec.base_state_dim), dtype=torch.bool),
        torch.zeros((1, spec.base_state_dim), dtype=torch.bool),
    ).shape == (1, 8)

    with pytest.raises(ValueError, match="non-empty scene"):
        CausalInputEncoder(
            DataSpec(**{**spec.__dict__, "scene_dim": 0}),
            ModelConfig(d_model=8, n_layers=1, n_heads=2, ff_dim=16),
            vocab_size=4,
        )

    invalid_batches = [
        ("history_state_vectors must have shape", "history_state_vectors", torch.zeros((1, 2, 7))),
        ("current_state_vectors must have shape", "current_state_vectors", torch.zeros((1, 1, 3))),
        ("current_state_vectors must have shape", "current_state_vectors", torch.zeros((1, 4))),
        ("history_state_vectors must have shape", "history_state_vectors", torch.zeros((1, 1, 4))),
        ("scene_vectors must have shape", "scene_vectors", torch.zeros((1, 1, 3))),
        ("history_skill_features must have shape", "history_skill_features", torch.zeros((1, 1, 2))),
        ("action legal mask", "action_legal_mask", torch.ones((1, 1), dtype=torch.bool)),
    ]
    for message, key, value in invalid_batches:
        batch = make_batch(spec, history_length=1)
        batch["history_state_reset_mask"] = torch.zeros_like(batch["history_state_reset_mask"])
        batch[key] = value
        with pytest.raises(ValueError, match=message):
            encoder._validate_batch(batch)
