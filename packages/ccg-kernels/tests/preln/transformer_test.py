"""Pre-Norm 的归一化参数与融合路径回归。"""

import pytest
import torch
from ccg_config.policy import TRANSFORMER_ACTIVATIONS
from ccg_kernels.preln.transformer import TraceableTransformerEncoderLayer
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
