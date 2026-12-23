"""Pre-Norm 的归一化参数与融合路径回归。"""


import pytest
import torch
from ccg_contracts.policy import TRANSFORMER_ACTIVATIONS
from ccg_fixtures.model import (
    attach_rope,
)
from ccg_kernels.attnres.attention_residual import FullAttentionResidual
from ccg_kernels.preln.transformer import TraceableTransformerEncoderLayer
from ccg_kernels.pytorch.backend import checkpoint
from torch import nn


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


@pytest.mark.parametrize("activation", ("gelu", "swiglu"))
def test_ffn_activation_checkpoint_preserves_forward_and_gradients(activation):
    from unittest.mock import patch

    torch.manual_seed(7)
    layer_kwargs = {
        "d_model": 8,
        "nhead": 2,
        "dim_feedforward": 16,
        "dropout": 0.1,
        "activation": activation,
        "batch_first": True,
        "norm_first": True,
    }
    eager = TraceableTransformerEncoderLayer(**layer_kwargs)
    checkpointed = TraceableTransformerEncoderLayer(**layer_kwargs)
    checkpointed.load_state_dict(eager.state_dict())
    checkpointed.set_activation_checkpoint_ffn(True)
    eager.train()
    checkpointed.train()

    eager_input = torch.randn(2, 5, 8, requires_grad=True)
    checkpointed_input = eager_input.detach().clone().requires_grad_(True)
    with patch.object(
        eager,
        "_ff_block_without_checkpoint",
        wraps=eager._ff_block_without_checkpoint,
    ) as eager_ffn, patch.object(
        checkpointed,
        "_ff_block_without_checkpoint",
        wraps=checkpointed._ff_block_without_checkpoint,
    ) as checkpointed_ffn:
        torch.manual_seed(123)
        eager_output = eager(eager_input)
        torch.manual_seed(123)
        checkpointed_output = checkpointed(checkpointed_input)
        eager_output.square().sum().backward()
        checkpointed_output.square().sum().backward()
        assert eager_ffn.call_count == 1
        assert checkpointed_ffn.call_count == 2

    assert torch.allclose(eager_output, checkpointed_output)
    assert torch.allclose(eager_input.grad, checkpointed_input.grad)
    for eager_parameter, checkpointed_parameter in zip(
        eager.parameters(), checkpointed.parameters()
    ):
        assert torch.allclose(eager_parameter.grad, checkpointed_parameter.grad)


@pytest.mark.parametrize("norm_first", [True, False])
@pytest.mark.parametrize("activation", ("gelu", "swiglu"))
def test_split_finish_layer_applies_ffn_dropout_once(norm_first, activation):
    from unittest.mock import patch

    from ccg_kernels.preln.transformer import finish_layer

    layer = TraceableTransformerEncoderLayer(
        d_model=8,
        nhead=2,
        dim_feedforward=16,
        dropout=0.25,
        activation=activation,
        batch_first=True,
        norm_first=norm_first,
    ).train()
    hidden = torch.randn(2, 3, 8)
    attended = torch.randn(2, 3, 8)

    with patch.object(
        layer.dropout2,
        "forward",
        wraps=layer.dropout2.forward,
    ) as dropout2:
        torch.manual_seed(123)
        actual = finish_layer(layer, hidden, attended)

    assert dropout2.call_count == 1

    torch.manual_seed(123)
    if norm_first:
        expected_hidden = hidden + layer.dropout1(attended)
        expected = expected_hidden + layer._ff_block(
            layer.norm2(expected_hidden)
        )
    else:
        expected_hidden = layer.norm1(hidden + layer.dropout1(attended))
        expected = layer.norm2(expected_hidden + layer._ff_block(expected_hidden))
    assert torch.allclose(actual, expected)


def test_attention_block_checkpoint_matches_sdpa_checkpoint():
    """整块 attention checkpoint 与只重算 SDPA 的前向输出、梯度必须一致。"""
    from ccg_kernels.causal.encoder import run_causal_encoder

    layer_kwargs = {
        "d_model": 8,
        "nhead": 4,
        "num_kv_heads": 1,
        "dim_feedforward": 16,
        "dropout": 0.1,
        "activation": "gelu",
        "batch_first": True,
        "norm_first": True,
    }

    def build_encoder(block: bool):
        torch.manual_seed(7)
        layer = TraceableTransformerEncoderLayer(**layer_kwargs)
        layer.set_activation_checkpoint_attention(True)
        layer.set_activation_checkpoint_attention_block(block)
        return attach_rope(
            nn.TransformerEncoder(
                layer, 1, norm=nn.RMSNorm(8, eps=1e-5, elementwise_affine=False),
            ).train()
        )

    base_tokens = torch.randn(2, 4, 8)
    encoded_template = {

        "valid": torch.cat((torch.ones((2, 2), dtype=torch.bool), torch.ones((2, 2), dtype=torch.bool)), dim=1),

    }

    def run(encoder):
        # 固定 attention dropout 的 RNG 起点，两种重算粒度必须走出同一套掩码。
        torch.manual_seed(29)
        tokens = base_tokens.detach().clone().requires_grad_(True)
        encoded = {**encoded_template, "tokens": tokens}
        hidden, layer_hidden, attentions, _ = run_causal_encoder(encoder, encoded)
        assert layer_hidden == attentions == ()
        loss = hidden.square().mean()
        loss.backward()
        gradients = {
            name: parameter.grad.detach().clone()
            for name, parameter in encoder.named_parameters()
            if parameter.grad is not None
        }
        return loss.detach(), tokens.grad.detach().clone(), gradients

    sdpa_loss, sdpa_input_grad, sdpa_grads = run(build_encoder(block=False))
    block_loss, block_input_grad, block_grads = run(build_encoder(block=True))

    torch.testing.assert_close(block_loss, sdpa_loss, atol=0, rtol=0)
    torch.testing.assert_close(block_input_grad, sdpa_input_grad, atol=0, rtol=0)
    assert set(block_grads) == set(sdpa_grads)
    for name, tensor in block_grads.items():
        torch.testing.assert_close(tensor, sdpa_grads[name], atol=0, rtol=0)


@pytest.mark.parametrize("num_kv_heads", (1, 2, 4))
def test_attention_activation_checkpoint_preserves_forward_and_gradients(num_kv_heads):
    from unittest.mock import patch

    from ccg_kernels.causal.encoder import run_causal_encoder

    torch.manual_seed(7)
    layer_kwargs = {
        "d_model": 8,
        "nhead": 4,
        "num_kv_heads": num_kv_heads,
        "dim_feedforward": 16,
        "dropout": 0.1,
        "activation": "gelu",
        "batch_first": True,
        "norm_first": True,
    }
    eager_layer = TraceableTransformerEncoderLayer(**layer_kwargs)
    checkpointed_layer = TraceableTransformerEncoderLayer(**layer_kwargs)
    checkpointed_layer.load_state_dict(eager_layer.state_dict())
    checkpointed_layer.set_activation_checkpoint_attention(True)
    eager = attach_rope(nn.TransformerEncoder(
        eager_layer, 1, norm=nn.RMSNorm(8, eps=1e-5, elementwise_affine=False),
    ).train())
    checkpointed = attach_rope(nn.TransformerEncoder(
        checkpointed_layer,
        1,
        norm=nn.RMSNorm(8, eps=1e-5, elementwise_affine=False),
    ).train())
    checkpointed.norm.load_state_dict(eager.norm.state_dict())

    eager_input = torch.randn(2, 4, 8, requires_grad=True)
    checkpointed_input = eager_input.detach().clone().requires_grad_(True)
    encoded = {
        "tokens": eager_input,

        "valid": torch.cat((torch.ones((2, 2), dtype=torch.bool), torch.ones((2, 2), dtype=torch.bool)), dim=1),

    }
    checkpointed_encoded = {**encoded, "tokens": checkpointed_input}
    with patch(
        "ccg_kernels.attention.attention_variants.checkpoint",
        wraps=checkpoint,
    ) as attention_checkpoint, patch(
        "torch.nn.functional.scaled_dot_product_attention",
        wraps=torch.nn.functional.scaled_dot_product_attention,
    ) as sdpa:
        torch.manual_seed(123)
        eager_output = run_causal_encoder(eager, encoded)
        sdpa.reset_mock()
        torch.manual_seed(123)
        checkpointed_output = run_causal_encoder(checkpointed, checkpointed_encoded)
        forward_call_count = num_kv_heads if num_kv_heads < 4 else 1
        assert sdpa.call_count == forward_call_count
        eager_output[0].square().sum().backward()
        checkpointed_output[0].square().sum().backward()
        assert sdpa.call_count == 2 * forward_call_count

    assert attention_checkpoint.call_count == 1
    for call in attention_checkpoint.call_args_list:
        # checkpoint 在广播之前保存输入，K/V 激活仍是压缩的头数。
        assert call.args[2].shape[1] == call.args[3].shape[1] == num_kv_heads
    assert torch.allclose(eager_output[0], checkpointed_output[0])
    assert torch.allclose(eager_input.grad, checkpointed_input.grad)
    for eager_parameter, checkpointed_parameter in zip(
        eager.parameters(), checkpointed.parameters()
    ):
        assert torch.allclose(eager_parameter.grad, checkpointed_parameter.grad)


@pytest.mark.parametrize("activation", ("gelu", "swiglu"))
@pytest.mark.parametrize("checkpoint_ffn,checkpoint_attention", ((True, False), (False, True), (True, True)))
def test_full_attention_residual_preserves_independent_sublayer_checkpoints(
    activation, checkpoint_ffn, checkpoint_attention,
):
    """局部深度聚合重算不改变 FFN/attention 的独立开关或 dropout 梯度。"""
    from unittest.mock import patch

    from ccg_kernels.causal.encoder import run_causal_encoder

    torch.manual_seed(7)
    layer_kwargs = {
        "d_model": 8,
        "nhead": 2,
        "dim_feedforward": 16,
        "dropout": 0.1,
        "activation": activation,
        "batch_first": True,
        "norm_first": True,
    }
    eager_layer = TraceableTransformerEncoderLayer(**layer_kwargs)
    checkpointed_layer = TraceableTransformerEncoderLayer(**layer_kwargs)
    eager = attach_rope(nn.TransformerEncoder(
        eager_layer, 2, norm=nn.RMSNorm(8, eps=1e-5, elementwise_affine=False),
    ).train())
    checkpointed = attach_rope(nn.TransformerEncoder(
        checkpointed_layer,
        2,
        norm=nn.RMSNorm(8, eps=1e-5, elementwise_affine=False),
    ).train())
    eager.attention_residual = FullAttentionResidual(d_model=8, num_queries=5)
    checkpointed.attention_residual = FullAttentionResidual(d_model=8, num_queries=5)
    with torch.no_grad():
        eager.attention_residual.pseudo_queries.normal_(std=0.15)
        for norm in eager.attention_residual.key_norms:
            norm.weight.uniform_(0.8, 1.2)
    checkpointed.load_state_dict(eager.state_dict())
    for layer in checkpointed.layers:
        layer.set_activation_checkpoint_ffn(checkpoint_ffn)
        layer.set_activation_checkpoint_attention(checkpoint_attention)

    eager_input = torch.randn(2, 4, 8, requires_grad=True)
    checkpointed_input = eager_input.detach().clone().requires_grad_(True)
    encoded = {
        "tokens": eager_input,

        "valid": torch.cat((torch.ones((2, 2), dtype=torch.bool), torch.ones((2, 2), dtype=torch.bool)), dim=1),

    }
    checkpointed_encoded = {**encoded, "tokens": checkpointed_input}

    # 参考只关闭深度聚合的重算，保留相同训练模式与 dropout。
    with patch(
        "ccg_kernels.attnres.attention_residual.checkpoint",
        side_effect=lambda function, *args, **_kwargs: function(*args),
    ):
        torch.manual_seed(123)
        eager_output = run_causal_encoder(eager, encoded)

    with patch(
        "ccg_kernels.causal.encoder.checkpoint",
        wraps=checkpoint,
    ) as block_checkpoint, patch(
        "ccg_kernels.preln.transformer.checkpoint",
        wraps=checkpoint,
    ) as ffn_checkpoint, patch(
        "ccg_kernels.attention.attention_variants.checkpoint",
        wraps=checkpoint,
    ) as attention_checkpoint:
        torch.manual_seed(123)
        checkpointed_output = run_causal_encoder(checkpointed, checkpointed_encoded)
        probe = torch.randn_like(eager_output[0])
        (eager_output[0] * probe).sum().backward()
        (checkpointed_output[0] * probe).sum().backward()

    assert block_checkpoint.call_count == 0
    assert sum(call.args[0].__name__ == "_ff_block_without_checkpoint"
               for call in ffn_checkpoint.call_args_list) == 2 * checkpoint_ffn
    assert attention_checkpoint.call_count == 2 * checkpoint_attention
    torch.testing.assert_close(eager_output[0], checkpointed_output[0])
    torch.testing.assert_close(eager_input.grad, checkpointed_input.grad)
    for eager_parameter, checkpointed_parameter in zip(
        eager.parameters(), checkpointed.parameters()
    ):
        torch.testing.assert_close(eager_parameter.grad, checkpointed_parameter.grad)


def test_full_attention_residual_checkpoint_preserves_partial_layer_granularity():
    """不同层分别启用 FFN 与整块 attention，仍与无重算参考一致。"""
    from copy import deepcopy
    from unittest.mock import patch

    from ccg_kernels.causal.encoder import run_causal_encoder

    layer_kwargs = {
        "d_model": 8,
        "nhead": 2,
        "dim_feedforward": 16,
        "dropout": 0.1,
        "activation": "gelu",
        "batch_first": True,
        "norm_first": True,
    }
    encoder = attach_rope(nn.TransformerEncoder(
        TraceableTransformerEncoderLayer(**layer_kwargs),
        2,
        norm=nn.RMSNorm(8, eps=1e-5, elementwise_affine=False),
    ).train())
    encoder.attention_residual = FullAttentionResidual(d_model=8, num_queries=5)
    with torch.no_grad():
        encoder.attention_residual.pseudo_queries.normal_(std=0.15)
    reference = deepcopy(encoder)
    encoder.layers[0].set_activation_checkpoint_ffn(True)
    encoder.layers[1].set_activation_checkpoint_attention(True)
    encoder.layers[1].set_activation_checkpoint_attention_block(True)

    tokens = torch.randn(2, 4, 8, requires_grad=True)
    reference_tokens = tokens.detach().clone().requires_grad_(True)
    encoded = {
        "tokens": tokens,

        "valid": torch.cat((torch.ones((2, 2), dtype=torch.bool), torch.ones((2, 2), dtype=torch.bool)), dim=1),

    }
    with patch(
        "ccg_kernels.attnres.attention_residual.checkpoint",
        side_effect=lambda function, *args, **_kwargs: function(*args),
    ):
        torch.manual_seed(29)
        expected = run_causal_encoder(reference, {**encoded, "tokens": reference_tokens})[0]

    with patch(
        "ccg_kernels.causal.encoder.checkpoint",
        wraps=checkpoint,
    ) as block_checkpoint, patch(
        "ccg_kernels.preln.transformer.checkpoint",
        wraps=checkpoint,
    ) as ffn_checkpoint, patch(
        "ccg_kernels.attention.attention_variants.checkpoint",
        wraps=checkpoint,
    ) as attention_checkpoint:
        torch.manual_seed(29)
        output = run_causal_encoder(encoder, encoded)
        probe = torch.randn_like(output[0])
        (expected * probe).sum().backward()
        (output[0] * probe).sum().backward()

    assert block_checkpoint.call_count == 1
    assert ffn_checkpoint.call_count == 1
    assert attention_checkpoint.call_count == 0
    torch.testing.assert_close(output[0], expected)
    torch.testing.assert_close(tokens.grad, reference_tokens.grad)
    for actual_parameter, expected_parameter in zip(encoder.parameters(), reference.parameters()):
        torch.testing.assert_close(actual_parameter.grad, expected_parameter.grad)
