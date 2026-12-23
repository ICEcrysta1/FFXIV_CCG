"""Transformer 编码 trace，供模型分析和调试共用。"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ModelTrace:
    """逐层与最终隐藏状态。未收集注意力时 attentions 为空，encoded 中无可视化掩码。"""

    encoded: dict[str, torch.Tensor]
    layer_hidden: tuple[torch.Tensor, ...]
    hidden: torch.Tensor
    attentions: tuple[torch.Tensor, ...]


@torch.no_grad()
def trace_encoder(encoder, encoded: dict[str, torch.Tensor], *, collect_attention: bool = True) -> ModelTrace:
    """收集逐层隐藏状态，仅在需要权重时构造完整注意力矩阵。"""
    from .causal_encoder import run_causal_encoder

    hidden, layer_hidden, attentions = run_causal_encoder(
        encoder,
        encoded,
        collect_layer_hidden=True,
        collect_attention=collect_attention,
    )
    traced_encoded = dict(encoded)
    if collect_attention:
        from ..attention.attention_masks import build_causal_attention_mask

        traced_encoded["attention_mask"] = build_causal_attention_mask(
            token_count=hidden.shape[1],
            device=hidden.device,
        )
    return ModelTrace(
        encoded=traced_encoded,
        layer_hidden=layer_hidden,
        hidden=hidden,
        attentions=attentions,
    )
