"""Transformer 编码 trace，供模型分析和调试共用。"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..attention.attention_masks import build_causal_attention_mask
from .encoder import run_causal_encoder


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
    output = run_causal_encoder(
        encoder,
        encoded,
        collect_layer_hidden=True,
        collect_attention=collect_attention,
    )
    traced_encoded = dict(encoded)
    if collect_attention:
        traced_encoded["attention_mask"] = build_causal_attention_mask(
            token_count=output.hidden.shape[1],
            device=output.hidden.device,
        )
    return ModelTrace(
        encoded=traced_encoded,
        layer_hidden=output.layer_hidden,
        hidden=output.hidden,
        attentions=output.attentions,
    )
