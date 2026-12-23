"""SwiGLU 公式、参数预算与 GELU 兼容性回归。"""

from copy import deepcopy
from dataclasses import asdict

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from common.policy.config import TRANSFORMER_ACTIVATIONS, ModelConfig
from common.policy.data.contracts.spec import DataSpec
from common.policy.model.layers.input_encoder import CausalInputEncoder
from common.policy.model.layers.transformer import TraceableTransformerEncoderLayer
from common.policy.model.model import CausalPolicyModel
from tests.training._causal_fixtures import make_checkpoint
from training.config import load_run_config


def test_swiglu_local_recomputation_keeps_only_low_precision_hidden_and_exact_gradients():
    torch.manual_seed(38)
    layer = TraceableTransformerEncoderLayer(
        d_model=16, nhead=4, dim_feedforward=48, activation="swiglu", dropout=0.0,
    ).train()
    reference = deepcopy(layer).eval()
    x = torch.randn(2, 8, 16, requires_grad=True)
    reference_x = x.detach().clone().requires_grad_()

    def forward(module, values):
        saved = []

        def pack(tensor):
            saved.append((tuple(tensor.shape), tensor.dtype))
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor), torch.autocast("cpu", dtype=torch.bfloat16):
            output = module._ff_block(values)
        return output, saved

    actual, saved = forward(layer, x)
    expected, original_saved = forward(reference, reference_x)
    hidden_shape = (2, 8, layer.linear1.out_features)
    assert sum(shape == hidden_shape and dtype == torch.float32 for shape, dtype in original_saved) == 5
    assert not any(shape == hidden_shape and dtype == torch.float32 for shape, dtype in saved)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    upstream = torch.randn_like(actual)
    actual.backward(upstream)
    expected.backward(upstream)
    torch.testing.assert_close(x.grad, reference_x.grad, rtol=0, atol=0)
    for projection in ("linear1", "gate_proj", "linear2"):
        for parameter, target in zip(getattr(layer, projection).parameters(),
                                     getattr(reference, projection).parameters(), strict=True):
            torch.testing.assert_close(parameter.grad, target.grad, rtol=0, atol=0)


def test_swiglu_local_recomputation_skips_outer_checkpoint_eval_no_grad_and_onnx(monkeypatch):
    from common.policy.model.layers import transformer

    original = transformer.checkpoint
    calls = []

    def record(function, *args, **kwargs):
        calls.append(kwargs)
        return original(function, *args, **kwargs)

    monkeypatch.setattr(transformer, "checkpoint", record)
    layer = TraceableTransformerEncoderLayer(
        d_model=8, nhead=2, dim_feedforward=24, activation="swiglu", dropout=0.0,
    )
    for training, grad_enabled, outer, exporting, expected in (
        (True, True, False, False, 1), (True, True, True, False, 1),
        (False, True, False, False, 0), (True, False, False, False, 0),
        (True, True, False, True, 0),
    ):
        calls.clear()
        layer.train(training)
        layer.set_activation_checkpoint_ffn(outer)
        monkeypatch.setattr(torch.onnx, "is_in_onnx_export", lambda exporting=exporting: exporting)
        with torch.set_grad_enabled(grad_enabled):
            layer._ff_block(torch.randn(1, 2, 8, requires_grad=True))
        assert len(calls) == expected
        if expected:
            assert calls[0]["use_reentrant"] is False
            assert calls[0].get("preserve_rng_state", True) is outer


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16))
def test_cuda_compiled_swiglu_matches_eager_gradients_without_fp32_hidden_storage(monkeypatch, dtype):
    if not torch.cuda.is_available():
        pytest.skip("需要 CUDA 验证真实融合门控前后向")
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("当前 CUDA 设备不支持 BF16")
    from common.policy.model.layers import transformer

    torch.manual_seed(39)
    layer = TraceableTransformerEncoderLayer(
        d_model=16, nhead=4, dim_feedforward=48, activation="swiglu", dropout=0.0,
    ).cuda().train()
    reference = deepcopy(layer).eval()
    x = torch.randn(2, 8, 16, device="cuda", requires_grad=True)
    reference_x = x.detach().clone().requires_grad_()
    saved, calls = [], []
    compiled = transformer._compiled_activation_hidden

    def record(*args, **kwargs):
        calls.append(True)
        return compiled(*args, **kwargs)

    def pack(tensor):
        saved.append((tuple(tensor.shape), tensor.dtype))
        return tensor

    def unexpected_checkpoint(*args, **kwargs):
        pytest.fail("CUDA 裸门控融合不应再调用局部 checkpoint")

    monkeypatch.setattr(transformer, "_compiled_activation_hidden", record)
    monkeypatch.setattr(transformer, "checkpoint", unexpected_checkpoint)
    # 编译前后向后再统计，避免把首次图构建混入反向保存量。
    with torch.autocast("cuda", dtype=dtype):
        warmup = layer._ff_block(x.detach().clone().requires_grad_())
    warmup.sum().backward()
    layer.zero_grad(set_to_none=True)
    calls.clear()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor), torch.autocast("cuda", dtype=dtype):
        actual = layer._ff_block(x)
    with torch.autocast("cuda", dtype=dtype):
        expected = reference._ff_block(reference_x)
    assert len(calls) == 1
    hidden_shape = (2, 8, layer.linear1.out_features)
    assert not any(shape == hidden_shape and saved_dtype == torch.float32 for shape, saved_dtype in saved)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    upstream = torch.randn_like(actual)
    actual.backward(upstream)
    expected.backward(upstream)
    torch.testing.assert_close(x.grad, reference_x.grad, rtol=0, atol=0)
    for projection in ("linear1", "gate_proj", "linear2"):
        for parameter, target in zip(getattr(layer, projection).parameters(),
                                     getattr(reference, projection).parameters(), strict=True):
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
            torch.testing.assert_close(parameter.grad, target.grad, rtol=0, atol=0)
    layer._skip_activation_checkpoint = True
    with torch.autocast("cuda", dtype=dtype):
        layer._ff_block(x)
    assert len(calls) == 1


@pytest.mark.parametrize("recompute", (False, True))
def test_cuda_packed_swiglu_matches_separate_projections(recompute):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("需要 CUDA BF16 验证合并投影")
    torch.manual_seed(41)
    layer = TraceableTransformerEncoderLayer(
        d_model=384, nhead=6, dim_feedforward=1536, activation="swiglu", dropout=0.0,
    ).cuda().train()
    reference = deepcopy(layer).eval()
    x = torch.randn(1, 257, 384, device="cuda", requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        actual = layer._ff_block(x, recompute_gate=recompute)
        expected = reference._ff_block(ref_x)
    upstream = torch.randn_like(actual)
    actual.backward(upstream)
    expected.backward(upstream)
    # 合并矩阵乘改变了输入梯度的累加顺序，按向量相对误差比较。
    for output, target in ((actual, expected), (x.grad, ref_x.grad)):
        assert (output.float() - target.float()).norm() < 0.015 * target.float().norm()
    for name in ("linear1", "gate_proj", "linear2"):
        for param, ref in zip(getattr(layer, name).parameters(), getattr(reference, name).parameters(), strict=True):
            assert (param.grad - ref.grad).norm() < 0.015 * ref.grad.norm()


@pytest.mark.parametrize("width", (768, 1365))
def test_cuda_swiglu_dropout_preserves_masks_and_packed_gradients(width):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("需要 CUDA BF16 验证门控与 dropout 融合反向")
    from common.policy.model.layers.transformer import (
        _packed_activation,
        _SwiGLUDropout,
    )

    torch.manual_seed(43)
    projected = (torch.randn(1, 257, 2 * width, device="cuda", dtype=torch.bfloat16) * 8).requires_grad_()
    grad = torch.randn_like(projected[..., :width])
    state = torch.cuda.get_rng_state()
    actual = _SwiGLUDropout.apply(projected, 10., 0.1)
    actual_grad, = torch.autograd.grad(actual, projected, grad)
    torch.cuda.set_rng_state(state)
    expected = F.dropout(_packed_activation(F.silu, projected, 10.), p=0.1)
    expected_grad, = torch.autograd.grad(expected, projected, grad)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)


def _activation_spec() -> DataSpec:
    return DataSpec(
        job_tag="black_mage",
        num_actions=2,
        base_state_dim=3, state_dim=(3) + 2 * (2),
        scene_dim=2,
        skill_feature_dim=1,
        num_scene_types=1,
        action_keys=("fire_iii", "fire_iv"),
        skill_feature_names=("potency",),
        action_to_vocab_id=(1, 2),
        action_is_gcd=(True, True),
    )


def _activation_config(activation: str) -> ModelConfig:
    return ModelConfig(
        d_model=8,
        n_layers=1,
        n_heads=2,
        num_kv_heads=1,
        ff_dim=16,
        dropout=0.0,
        transformer_activation=activation,
    )


def _activation_batch() -> dict[str, torch.Tensor]:
    return {
        "history_skill_ids": torch.ones((1, 1), dtype=torch.long),
        "history_skill_features": torch.zeros((1, 1, 1)),
        "history_state_vectors": torch.nn.functional.pad(torch.zeros((1, 1, 3)), (0, 4)),
        "history_state_null_mask": torch.zeros((1, 1, 3), dtype=torch.bool),
        "history_state_reset_mask": torch.ones((1, 1, 3), dtype=torch.bool),
        "history_dead_positions": torch.empty((1, 0), dtype=torch.long),
        "history_dead_mask": torch.zeros((1, 0), dtype=torch.bool),
        "history_mask": torch.ones((1, 1), dtype=torch.bool),
        "current_state_vectors": torch.nn.functional.pad(torch.zeros((1, 3)), (0, 4)),
        "current_state_null_mask": torch.zeros((1, 3), dtype=torch.bool),
        "current_state_reset_mask": torch.zeros((1, 3), dtype=torch.bool),
        "action_legal_mask": torch.ones((1, 2), dtype=torch.bool),
        "scene_vectors": torch.zeros((1, 1, 2)),
        "scene_types": torch.zeros((1, 1), dtype=torch.long),
        "scene_mask": torch.ones((1, 1), dtype=torch.bool),
    }


@pytest.mark.parametrize("bias", (True, False))
def test_swiglu_matches_explicit_gate_formula_and_gradients(bias):
    torch.manual_seed(37)
    layer = TraceableTransformerEncoderLayer(
        d_model=8, nhead=2, dim_feedforward=24, dropout=0.0,
        activation="swiglu", bias=bias, dtype=torch.float32, swiglu_limit=2.0,
    )
    with torch.no_grad():
        layer.gate_proj.weight.mul_(10)
        layer.linear1.weight.mul_(10)
    reference = deepcopy(layer)
    x = torch.randn(2, 3, 8, dtype=torch.float32, requires_grad=True)
    reference_x = x.detach().clone().requires_grad_(True)

    actual = layer._ff_block(x)
    # 展开 sigmoid 公式，独立验证门控、逐元素乘法与三个投影的梯度。
    gate = F.linear(reference_x, reference.gate_proj.weight, reference.gate_proj.bias)
    up = F.linear(reference_x, reference.linear1.weight, reference.linear1.bias)
    assert gate.min() < -2 and gate.max() > 2 and up.min() < -2 and up.max() > 2
    gate, up = gate.clamp(max=2.0), up.clamp(-2.0, 2.0)
    expected = F.linear(
        (gate * torch.sigmoid(gate)) * up,
        reference.linear2.weight,
        reference.linear2.bias,
    )
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
    gradient = torch.randn_like(actual)
    actual.backward(gradient)
    expected.backward(gradient)
    torch.testing.assert_close(x.grad, reference_x.grad, atol=2e-6, rtol=2e-6)
    for name in ("gate_proj", "linear1", "linear2"):
        for parameter_name, parameter in getattr(layer, name).named_parameters():
            reference_parameter = getattr(getattr(reference, name), parameter_name)
            assert parameter.grad is not None
            torch.testing.assert_close(
                parameter.grad, reference_parameter.grad, atol=2e-6, rtol=2e-6,
            )


def test_swiglu_matches_gelu_matrix_parameter_budget():
    kwargs = {"d_model": 8, "nhead": 2, "dim_feedforward": 3072}
    gelu = TraceableTransformerEncoderLayer(**kwargs, activation="gelu")
    swiglu = TraceableTransformerEncoderLayer(**kwargs, activation="swiglu")

    assert gelu.linear1.out_features == 3072
    assert swiglu.linear1.out_features == 2048
    assert swiglu.gate_proj.out_features == 2048
    assert swiglu.linear2.in_features == 2048
    assert sum(
        projection.weight.numel()
        for projection in (swiglu.linear1, swiglu.gate_proj, swiglu.linear2)
    ) == sum(projection.weight.numel() for projection in (gelu.linear1, gelu.linear2))
    assert gelu.gate_proj is None


@pytest.mark.parametrize("activation", ("gelu", "relu"))
@pytest.mark.parametrize("norm_first", (True, False))
def test_existing_ffn_keeps_torch_weights_forward_and_gradients(activation, norm_first):
    kwargs = {
        "d_model": 8, "nhead": 2, "dim_feedforward": 24, "dropout": 0.0,
        "activation": activation, "norm_first": norm_first,
        "batch_first": True, "dtype": torch.float32,
    }
    torch.manual_seed(41)
    original = nn.TransformerEncoderLayer(**kwargs)
    # 参考层只替换归一化；投影初始化、FFN、attention 和残差布局继续由 PyTorch 实现。
    original.norm1 = nn.RMSNorm(8, eps=1e-5, elementwise_affine=False, dtype=torch.float32)
    original.norm2 = nn.RMSNorm(8, eps=1e-5, elementwise_affine=False, dtype=torch.float32)
    torch.manual_seed(41)
    current = TraceableTransformerEncoderLayer(**kwargs)

    assert current.state_dict().keys() == original.state_dict().keys()
    for name, tensor in current.state_dict().items():
        torch.testing.assert_close(tensor, original.state_dict()[name], atol=0, rtol=0)
    x = torch.randn(2, 3, 8, dtype=torch.float32, requires_grad=True)
    original_x = x.detach().clone().requires_grad_(True)
    actual, expected = current(x), original(original_x)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    gradient = torch.randn_like(actual)
    actual.backward(gradient)
    expected.backward(gradient)
    torch.testing.assert_close(x.grad, original_x.grad, atol=0, rtol=0)
    for (name, parameter), (original_name, original_parameter) in zip(
        current.named_parameters(), original.named_parameters(), strict=True,
    ):
        assert name == original_name
        torch.testing.assert_close(parameter.grad, original_parameter.grad, atol=0, rtol=0)


@pytest.mark.parametrize("activation", TRANSFORMER_ACTIVATIONS)
@pytest.mark.parametrize("norm_first", (True, False))
def test_eval_does_not_bypass_rms_norm_with_fused_layer_norm_path(activation, norm_first, monkeypatch):
    layer = TraceableTransformerEncoderLayer(
        d_model=8, nhead=2, dim_feedforward=24, dropout=0.0,
        activation=activation, batch_first=True, norm_first=norm_first,
        dtype=torch.float32,
    ).eval()
    x = torch.randn(2, 3, 8, dtype=torch.float32)
    expected = layer(x)

    def reject_gelu_fastpath(*args, **kwargs):
        pytest.fail("RMSNorm must not use the fused LayerNorm encoder path")

    monkeypatch.setattr(torch, "_transformer_encoder_layer_fwd", reject_gelu_fastpath)
    with torch.no_grad():
        actual = layer(x)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("activation", TRANSFORMER_ACTIVATIONS)
@pytest.mark.parametrize("norm_first", (True, False))
def test_outer_encoder_eval_keeps_unparameterized_rms_path(activation, norm_first, monkeypatch):
    """外层 Encoder 也不能把无参数 RMS 的层交给 LayerNorm 专用融合路径。"""
    layer = TraceableTransformerEncoderLayer(
        d_model=8, nhead=2, dim_feedforward=24, dropout=0.0,
        activation=activation, batch_first=True, norm_first=norm_first,
        dtype=torch.float32,
    )
    encoder = nn.TransformerEncoder(
        layer, 2,
        norm=nn.RMSNorm(8, eps=1e-5, elementwise_affine=False, dtype=torch.float32),
    ).eval()
    x = torch.randn(2, 3, 8, dtype=torch.float32)
    expected = encoder(x)

    def reject_layer_norm_fastpath(*args, **kwargs):
        pytest.fail("RMSNorm encoder must not use the fused LayerNorm path")

    monkeypatch.setattr(torch, "_transformer_encoder_layer_fwd", reject_layer_norm_fastpath)
    with torch.no_grad():
        actual = encoder(x)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)


def test_layer_rms_norm_honors_custom_epsilon_without_affine_parameters():
    layer = TraceableTransformerEncoderLayer(
        d_model=8, nhead=2, layer_norm_eps=2e-4, dtype=torch.float32,
    )
    for norm in (layer.norm1, layer.norm2):
        assert isinstance(norm, nn.RMSNorm)
        assert norm.eps == 2e-4
        assert norm.elementwise_affine is False
        assert list(norm.parameters()) == []


@pytest.mark.parametrize("activation", TRANSFORMER_ACTIVATIONS)
def test_model_forward_and_trace_match_with_all_parameter_gradients(activation):
    """完整模型的正式前向与 trace 一致，且所有参数获得有限梯度。"""
    torch.manual_seed(57)
    model = CausalPolicyModel(
        _activation_spec(), _activation_config(activation), vocab_size=4,
    ).eval()
    expected_activation = {"gelu": F.gelu, "relu": F.relu, "swiglu": F.silu}[activation]
    assert all(layer.activation is expected_activation for layer in model.encoder.layers)
    batch = _activation_batch()
    output = model(batch)
    traced = model.trace(batch)
    torch.testing.assert_close(
        output["logits"], model.score_hidden(traced.encoded, traced.hidden, batch),
        atol=2e-6, rtol=2e-6,
    )
    output["logits"].square().mean().backward()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize("activation", ("gelu", "relu", "swiglu"))
def test_activation_config_and_checkpoint_roundtrip(tmp_path, activation):
    path = tmp_path / "config.yaml"
    path.write_text(
        f'model:\n  transformer_activation: " {activation.upper()} "\n  ff_dim: 3072\n',
        encoding="utf-8", newline="\n",
    )
    config = load_run_config(path).model
    assert config.transformer_activation == activation
    assert config.ff_dim == 3072
    assert CausalPolicyModel.checkpoint_model_config(
        make_checkpoint(config=config)
    ) == config


def test_checkpoint_without_new_input_contract_is_rejected():
    with pytest.raises(TypeError, match="missing input_contract"):
        CausalPolicyModel.checkpoint_model_config({"model_config": asdict(ModelConfig())})


def test_checkpoint_rejects_unknown_activation():
    checkpoint = make_checkpoint()
    checkpoint["model_config"]["transformer_activation"] = "swish"
    with pytest.raises(ValueError, match="transformer_activation must be"):
        CausalPolicyModel.checkpoint_model_config(checkpoint)


def test_independent_skill_and_state_embeddings_match_explicit_formula():
    torch.manual_seed(29)
    encoder = CausalInputEncoder(
        _activation_spec(),
        _activation_config("swiglu"),
        vocab_size=4,
    ).eval()
    batch = _activation_batch()
    batch["history_skill_features"] = torch.randn(1, 1, 1, dtype=torch.float32)
    batch["history_state_vectors"] = torch.nn.functional.pad(torch.randn(1, 1, 3, dtype=torch.float32), (0, 4))
    batch["history_state_null_mask"] = torch.tensor([[[True, False, True]]])
    actual = encoder.embed_history(batch)
    skill_content = F.embedding(batch["history_skill_ids"], encoder.skill_embed.weight) + F.linear(
        batch["history_skill_features"], encoder.skill_feat_proj.weight, encoder.skill_feat_proj.bias,
    )
    state_content = F.linear(batch["history_state_vectors"], encoder.state_proj.weight, encoder.state_proj.bias) + F.linear(
        batch["history_state_null_mask"].float(), encoder.state_null_proj.weight,
    )
    # 独立内容投影不先归一化；role 相加后的统一 RMS 由完整编码入口负责。
    assert actual["skill"].dtype == actual["state"].dtype == torch.float32
    torch.testing.assert_close(actual["skill"], skill_content, atol=0, rtol=0)
    torch.testing.assert_close(actual["state"], state_content, atol=0, rtol=0)
    assert not any("pair_fusion" in name for name, _ in encoder.named_parameters())
