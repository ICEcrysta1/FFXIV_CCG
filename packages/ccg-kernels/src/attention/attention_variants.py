"""因果编码器的注意力变体与单段 attention 执行。"""

from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint

from .attention_masks import (
    SegmentAttentionMask,
    build_segment_mask,
)
from .attention_utils import (
    kv_head_count,
    merge_heads,
)
from .grouped_attention import expand_kv_heads, scaled_dot_product_attention


def can_pack(encoder, device, dtype):
    attention = encoder.layers[0].self_attn
    if device.type != "cuda" or not torch.backends.cuda.flash_sdp_enabled() or attention.dropout >= 1.0:
        return False
    # 按当前设备的训练后端选择可用头宽。只需张量元数据，捕获和动态路径共用。
    width = encoder.rotary_position_encoding.head_dim
    q = torch.empty((1, attention.num_heads, 1, width), dtype=dtype, device=device, requires_grad=True)
    k = q[:, :kv_head_count(attention)]
    params = torch.backends.cuda.SDPAParams(q, k, k, None, attention.dropout, True, True)
    return torch.backends.cuda.can_use_flash_attention(params)


def run_head_attention(
    layer,
    query_heads: torch.Tensor,
    key_heads: torch.Tensor,
    value_heads: torch.Tensor,
    *,
    key_valid: torch.Tensor | None = None,
    causal: bool,
    causal_offset: int = 0,
    collect_attention: bool,
    force_explicit_mask: bool = False,
    segment_mask: SegmentAttentionMask | None = None,
):
    """执行单段 attention 并投影，供 prefix/KV-cache 路径复用。"""
    if key_heads.shape[1] != value_heads.shape[1]:
        raise ValueError(
            "key and value head counts must match: "
            f"{key_heads.shape[1]} != {value_heads.shape[1]}"
        )
    if query_heads.shape[1] % key_heads.shape[1] != 0:
        raise ValueError(
            "query head count must be divisible by key/value head count: "
            f"{query_heads.shape[1]} % {key_heads.shape[1]} != 0"
        )
    query_count = query_heads.shape[2]
    key_count = key_heads.shape[2]
    if segment_mask is None:
        if key_valid is None:
            raise ValueError("attention requires either key_valid or a precomputed mask")
        segment_mask = build_segment_mask(
            key_valid,
            query_count=query_count,
            key_count=key_count,
            causal=causal,
            causal_offset=causal_offset,
            force_explicit_mask=force_explicit_mask,
        )
    allowed = segment_mask.allowed
    if collect_attention:
        if allowed is None and causal:
            query_positions = torch.arange(
                query_count,
                device=key_heads.device,
            ).view(1, 1, query_count, 1) + causal_offset
            key_positions = torch.arange(
                key_count,
                device=key_heads.device,
            ).view(1, 1, 1, key_count)
            allowed = key_positions <= query_positions
        attended, weights = manual_attention(query_heads, key_heads, value_heads, allowed)
    else:
        fully_blocked = segment_mask.fully_blocked
        safe_allowed = segment_mask.attn_mask
        dropout_p = float(layer.self_attn.dropout) if layer.training else 0.0

        def sdpa(query_value, key_value, value_value):
            with layer._debug_stage("attention"):
                cu = segment_mask.cu_seqlens
                if cu is not None:
                    # 变长核按样本边界独立计算，保留训练 dropout 和共享 K/V 头。
                    # ATen 入口不经过 SDPA 的自动类型转换，归一化后的 Q/K 需转回 V 的精度。
                    q, k, v = (x[0].transpose(0, 1).to(value_value.dtype)
                               for x in (query_value, key_value, value_value))
                    # 变长核要求头宽按 8 对齐，补零不能改变点积缩放或输出投影的输入宽度。
                    width = q.shape[-1]
                    padding = -width % 8
                    if padding:
                        q, k, v = (torch.nn.functional.pad(x, (0, padding)) for x in (q, k, v))
                    limit = segment_mask.max_seqlen
                    result = torch.ops.aten._flash_attention_forward(
                        q, k, v, cu, cu, limit, limit, dropout_p, True, False,
                        scale=width ** -0.5 if padding else None,
                    )[0]
                    if padding:
                        result = result[..., :width]
                    return result.transpose(0, 1).unsqueeze(0)
                return scaled_dot_product_attention(
                    query_value,
                    key_value,
                    value_value,
                    attn_mask=safe_allowed,
                    dropout_p=dropout_p,
                    is_causal=segment_mask.is_causal,
                )

        if (
            layer.activation_checkpoint_attention
            and not layer._skip_activation_checkpoint
            and layer.training
            and torch.is_grad_enabled()
        ):
            attended = checkpoint(
                sdpa,
                query_heads,
                key_heads,
                value_heads,
                use_reentrant=False,
            )
        else:
            attended = sdpa(query_heads, key_heads, value_heads)
        if fully_blocked is not None:
            attended = attended.masked_fill(fully_blocked.unsqueeze(-1), 0.0)
        weights = None

    return layer.self_attn.out_proj(merge_heads(attended)), weights


def manual_attention(
    query_heads: torch.Tensor,
    key_heads: torch.Tensor,
    value_heads: torch.Tensor,
    allowed: torch.Tensor | None,
):
    """trace 专用的权重计算，不参与正式训练/推理路径。"""
    key_heads = expand_kv_heads(key_heads, query_heads.shape[1])
    value_heads = expand_kv_heads(value_heads, query_heads.shape[1])
    scale = query_heads.shape[-1] ** -0.5
    scores = torch.matmul(query_heads, key_heads.transpose(-2, -1)) * scale
    if allowed is None:
        weights = torch.softmax(scores, dim=-1)
    else:
        fully_blocked = ~allowed.any(dim=-1)
        safe_allowed = allowed | fully_blocked.unsqueeze(-1)
        weights = torch.softmax(
            scores.masked_fill(~safe_allowed, torch.finfo(scores.dtype).min),
            dim=-1,
        )
        weights = weights.masked_fill(~allowed, 0.0)
    return torch.matmul(weights, value_heads), weights
