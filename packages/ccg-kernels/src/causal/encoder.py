"""单一因果序列的共享 Transformer 执行路径。"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch.utils.checkpoint import checkpoint

from ..attention.attention_masks import (
    SegmentAttentionMask,
    build_segment_mask,
)
from ..attention.attention_utils import (
    kv_head_count,
    project_qkv,
    split_heads,
)
from ..attention.attention_variants import can_pack, run_head_attention
from ..cuda_graph.training import capture_packed_graph
from ..normalization.qk import (
    compiled_rotate_normalize_qk,
    rotate_normalize_qk,
)
from ..packing.sequence import pack_tokens
from ..preln.transformer import finish_layer


class AttentionPrefix(NamedTuple):
    """主干末层已经旋转的 K 和对应 V，保留反向传播路径。"""

    key: torch.Tensor
    value: torch.Tensor
    valid: torch.Tensor


class EncoderOutput(NamedTuple):
    hidden: torch.Tensor
    layer_hidden: tuple[torch.Tensor, ...] = ()
    attentions: tuple[torch.Tensor, ...] = ()
    prefix: AttentionPrefix | None = None


def run_causal_layer(
    layer,
    hidden: torch.Tensor,
    *,
    key_valid: torch.Tensor,
    position_ids: torch.Tensor,
    rotary_position_encoding,
    rotary_cosine_sine: tuple[torch.Tensor, torch.Tensor] | None = None,
    existing_key: torch.Tensor | None = None,
    existing_value: torch.Tensor | None = None,
    existing_length: int = 0,
    attention_residual=None,
    residual_mix=None,
    pre_mix: torch.Tensor | None = None,
    layer_index: int = 0,
    sources: list[torch.Tensor] | None = None,
    collect_attention: bool = False,
    force_explicit_mask: bool = False,
    segment_mask=None,
    readout_indices: torch.Tensor | None = None,
    initial_tokens: torch.Tensor | None = None,
    recompute_gate: bool = False,
):
    """编码完整序列或新增因果后缀，返回残差流、包含前缀的 K/V、注意力和下个 pre。

    Full AttnRes 的 hidden 已由调用方或上一层聚合，本层追加两个子层源。
    """
    packed = segment_mask is not None and segment_mask.cu_seqlens is not None
    if residual_mix is not None:
        if attention_residual is not None:
            raise ValueError("Hyper-Connections and Full AttnRes are mutually exclusive")
        if not layer.norm_first or hidden.ndim != 4 or pre_mix is None:
            raise ValueError("Hyper-Connections requires Pre-Norm residual streams and pre_mix")
        attn_mix, ffn_mix = residual_mix[2 * layer_index:2 * layer_index + 2]
        initial = attn_mix.initial_projection(initial_tokens, pre_mix, layer.norm1) if initial_tokens is not None else None
        if initial is not None:
            attention_hidden, attn_pre, attn_post, attn_comb, hidden = initial
        else:
            # 首层四路相同且固定读取第一路。小批次直接归一化原始输入，省去展开流的专用编译。
            if initial_tokens is not None:
                attention_hidden = layer.norm1(initial_tokens)
            else:
                attention_hidden, hidden = attn_mix.collapse_with_residual(hidden, pre_mix, layer.norm1, packed=packed)
            # 末层注意力仍读取完整历史，之后的残差混合与 FFN 只影响各自位置。
            if readout_indices is not None:
                hidden = hidden.index_select(1, readout_indices)
            attn_pre, attn_post, attn_comb, hidden = attn_mix.mixes_with_residual(hidden)
    else:
        attention_hidden = hidden
    if attention_residual is not None and (not layer.norm_first or sources is None):
        raise ValueError("Full AttnRes requires Pre-LN layers and a source list")

    def attend(attention_hidden):
        attention_input = layer.norm1(attention_hidden) if layer.norm_first and residual_mix is None else attention_hidden
        query, key, value = project_qkv(layer.self_attn, attention_input)
        rotate_normalize = compiled_rotate_normalize_qk if packed else rotate_normalize_qk
        query_heads, key_heads = rotate_normalize(
            rotary_position_encoding,
            split_heads(query, layer.self_attn.num_heads),
            split_heads(key, kv_head_count(layer.self_attn)),
            position_ids,
            rotary_cosine_sine,
            layer.qk_norm_scale,
        )
        value_heads = split_heads(value, kv_head_count(layer.self_attn))
        if existing_key is None:
            all_key, all_value = key_heads, value_heads
        else:
            all_key = torch.cat((existing_key, key_heads), dim=2)
            all_value = torch.cat((existing_value, value_heads), dim=2)
        attended, weights = run_head_attention(
            layer,
            query_heads,
            all_key,
            all_value,
            key_valid=key_valid,
            causal=True,
            causal_offset=existing_length,
            collect_attention=collect_attention,
            force_explicit_mask=force_explicit_mask,
            segment_mask=segment_mask,
        )
        return attended, all_key, all_value, weights

    if (
        layer.activation_checkpoint_attention
        and layer.activation_checkpoint_attention_block
        and not layer._skip_activation_checkpoint
        and layer.training
        and torch.is_grad_enabled()
        and not collect_attention
    ):
        def attention_block(block_hidden):
            # 整块重算已覆盖 SDPA，不再嵌套它自己的 checkpoint。
            was_skipped = layer._skip_activation_checkpoint
            layer._skip_activation_checkpoint = True
            try:
                return attend(block_hidden)[:3]
            finally:
                layer._skip_activation_checkpoint = was_skipped

        attended, key, value = checkpoint(attention_block, attention_hidden, use_reentrant=False)
        weights = None
    else:
        attended, key, value, weights = attend(attention_hidden)

    if residual_mix is not None:
        if readout_indices is not None:
            attended = attended.index_select(1, readout_indices)
        hidden = attn_mix.combine(layer.dropout1(attended), hidden, attn_post, attn_comb)
        pre_mix, ffn_post, ffn_comb, hidden = ffn_mix.mixes_with_residual(hidden)
        ffn_input, hidden = ffn_mix.collapse_with_residual(hidden, attn_pre, layer.norm2, packed=packed)
        output = layer._ff_block(ffn_input, recompute_gate=recompute_gate)
        hidden = ffn_mix.combine(output, hidden, ffn_post, ffn_comb)
    elif attention_residual is not None:
        sources.append(layer.dropout1(attended))
        sources.append(layer._ff_block(layer.norm2(attention_residual(sources, 2 * layer_index + 1))))
        # 此聚合同时是下一层 attention 的输入，层边界不再重复计算同一个 query。
        hidden = attention_residual(sources, 2 * layer_index + 2)
    else:
        hidden = finish_layer(layer, hidden, attended)
    return hidden, key, value, weights, pre_mix


def initialize_encoder_state(encoder, tokens: torch.Tensor):
    """训练、增量缓存与分析共用初始残差布局。"""
    residual_mix = getattr(encoder, "residual_mix", None)
    if residual_mix is not None:
        hidden, pre_mix = residual_mix[0].expand(tokens)
        return hidden, pre_mix, None
    residual = getattr(encoder, "attention_residual", None)
    sources = [tokens] if residual is not None else None
    return (residual(sources, 0) if residual is not None else tokens), None, sources


def collapse_encoder_state(encoder, hidden: torch.Tensor, pre_mix: torch.Tensor | None, norm=None):
    """按最后一个子层的 pre 读取流，保持分析和最终读出为三维 token。"""
    residual_mix = getattr(encoder, "residual_mix", None)
    if residual_mix is not None:
        return residual_mix[0].collapse(hidden, pre_mix, norm)
    return norm(hidden) if norm is not None else hidden


def run_causal_encoder(
    encoder,
    encoded: dict[str, torch.Tensor],
    *,
    collect_layer_hidden: bool = False,
    collect_attention: bool = False,
    force_explicit_mask: bool = False,
    current_only: bool = False,
    training_graph=None,
    return_prefix: bool = False,
) -> EncoderOutput:
    """按窗口做因果编码，current_only 仅读出有监督的状态，推理默认读末位。"""
    tokens = encoded["tokens"]
    valid = encoded["valid"]
    position_ids = encoded.get("position_ids")
    if position_ids is None:
        position_ids = torch.arange(tokens.shape[1], device=tokens.device).unsqueeze(0).expand(
            tokens.shape[0], -1,
        )
    cu = encoded.get("cu_seqlens")
    if position_ids.shape != tokens.shape[:2] or (cu is None and valid.shape != tokens.shape[:2]):
        raise ValueError("positions and validity must match the encoded token layout")
    rotary = getattr(encoder, "rotary_position_encoding", None)
    if rotary is None:
        raise ValueError("encoder is missing the required RotaryPositionEncoding module")
    collect_layer_hidden = collect_layer_hidden or collect_attention
    readout = None
    rows = encoded.get("decision_rows") if current_only else None
    if (
        current_only and encoder.training and not collect_layer_hidden and not force_explicit_mask
        and tokens.is_cuda and torch.is_autocast_enabled("cuda")
        and not torch.jit.is_tracing() and not torch.onnx.is_in_onnx_export()
        and (cu is not None or can_pack(encoder, tokens.device, torch.get_autocast_dtype("cuda")))
    ):
        if cu is None:
            tokens, position_ids, cu = pack_tokens(tokens, position_ids, valid, encoded.get("_packed_count"))
        else:
            # BC 输入投影前已压紧，只需复用样本边界。
            if tokens.shape[0] != 1 or cu.shape != (valid.shape[0] + 1,):
                raise ValueError("packed input must provide one boundary per sample")
        readout = cu[1:] - 1
        if rows is not None:
            readout = readout.index_select(0, rows) - encoded["decision_offsets"].int()
        if training_graph is not None and torch.is_grad_enabled():
            result = training_graph(tokens, position_ids, cu, readout)
            if result is not None:
                if return_prefix:
                    hidden, key, value = result
                    return EncoderOutput(hidden, prefix=_unpack_prefix(key, value, cu, valid.shape[1]))
                return EncoderOutput(result)
        mask = SegmentAttentionMask(None, None, None, True, cu_seqlens=cu, max_seqlen=valid.shape[1])
    else:
        if cu is not None:
            raise ValueError("packed input requires variable-length attention")
        mask = build_segment_mask(
            valid,
            query_count=tokens.shape[1],
            key_count=tokens.shape[1],
            causal=True,
            force_explicit_mask=force_explicit_mask,
        )
    output = _run_encoder_layers(
        encoder, tokens, position_ids, mask, readout, valid=valid, current_only=current_only and rows is None,
        collect_layer_hidden=collect_layer_hidden,
        collect_attention=collect_attention, force_explicit_mask=force_explicit_mask,
        return_prefix=return_prefix,
    )
    if rows is not None and cu is None:
        # 普通批次的末状态固定在最后一列，历史与末状态之间可能有 padding。
        offsets = encoded["decision_offsets"]
        columns = torch.where(offsets == 0, valid.shape[1] - 1, valid.sum(1)[rows] - 1 - offsets)
        output = output._replace(hidden=output.hidden[rows, columns])
    if return_prefix and cu is not None:
        return output._replace(prefix=_unpack_prefix(output.prefix.key, output.prefix.value, cu, valid.shape[1]))
    return output


def _unpack_prefix(key, value, cu, width):
    # 原始 valid 中的空位与压紧的 K/V 不对应，按实际边界恢复各样本。
    offsets = torch.arange(width, device=cu.device)
    valid = offsets < (cu[1:] - cu[:-1])[:, None]
    indices = (cu[:-1, None] + offsets.masked_fill(~valid, 0)).flatten()

    def unpack(x):
        return x[0].index_select(1, indices).unflatten(1, (-1, width)).transpose(0, 1)

    return AttentionPrefix(unpack(key), unpack(value), valid)


def _run_encoder_layers(encoder, tokens, position_ids, mask, readout, *, valid=None, current_only=True,
                        collect_layer_hidden=False, collect_attention=False, force_explicit_mask=False,
                        recompute_gate=False, return_prefix=False):
    rotary = encoder.rotary_position_encoding
    residual = getattr(encoder, "attention_residual", None)
    residual_mix = getattr(encoder, "residual_mix", None)
    rotary_cosine_sine = rotary._cos_sin(position_ids)
    if readout is not None:
        rotary_cosine_sine = tuple(t.to(torch.get_autocast_dtype("cuda")) for t in rotary_cosine_sine)

    hidden, pre_mix, sources = initialize_encoder_state(encoder, tokens)
    layer_hidden, attentions = [], []
    for index, layer in enumerate(encoder.layers):
        hidden, key, value, attention, pre_mix = run_causal_layer(
            layer,
            hidden,
            key_valid=valid,
            position_ids=position_ids,
            rotary_position_encoding=rotary,
            rotary_cosine_sine=rotary_cosine_sine,
            attention_residual=residual,
            residual_mix=residual_mix,
            pre_mix=pre_mix,
            layer_index=index,
            sources=sources,
            collect_attention=collect_attention,
            force_explicit_mask=force_explicit_mask,
            segment_mask=mask,
            readout_indices=readout if index == len(encoder.layers) - 1 else None,
            initial_tokens=tokens if index == 0 and readout is not None and len(encoder.layers) > 1 else None,
            recompute_gate=recompute_gate and index < len(encoder.layers) - 1,
        )
        if collect_layer_hidden:
            layer_hidden.append(collapse_encoder_state(encoder, hidden, pre_mix))
            if collect_attention:
                attentions.append(attention)
    hidden = collapse_encoder_state(encoder, hidden, pre_mix, encoder.norm)
    if readout is not None:
        hidden = hidden[0] if residual_mix is not None else hidden[0].index_select(0, readout)
    elif current_only:
        hidden = hidden[:, -1]
    prefix = AttentionPrefix(key, value, valid) if return_prefix else None
    return EncoderOutput(hidden, tuple(layer_hidden), tuple(attentions), prefix)


class _PackedEncoder(torch.nn.Module):
    """仅捕获固定形状的训练主干，输入编码、损失和优化器仍逐批执行。"""

    def __init__(self, encoder, batch_size, capacity, dtype, return_prefix):
        super().__init__()
        self.encoder = encoder
        self.capacity = capacity
        self.dtype = dtype
        self.batch_size = batch_size
        self.return_prefix = return_prefix

    def forward(self, tokens, positions, cu, readout):
        # 将补齐区划为独立序列，绝不延长最后一条样本，也不参与读出。
        tail = torch.arange(1, self.batch_size + 1, dtype=cu.dtype, device=cu.device)
        ends = (cu[-1] + tail * self.capacity).clamp_max(tokens.shape[1])
        mask = SegmentAttentionMask(None, None, None, True, torch.cat((cu, ends)), self.capacity)
        with torch.autocast("cuda", dtype=self.dtype, cache_enabled=False):
            output = _run_encoder_layers(
                self.encoder, tokens, positions, mask, readout,
                recompute_gate=tokens.shape[1] == self.batch_size * self.capacity,
                return_prefix=self.return_prefix,
            )
            if self.return_prefix:
                return output.hidden, output.prefix.key, output.prefix.value
            return output.hidden


def capture_training_graph(encoder, batch_size, capacity, dtype, *, return_prefix=False):
    """仅压紧注意力支持固定形状的训练图。"""
    if not can_pack(encoder, next(encoder.parameters()).device, dtype):
        return None
    return capture_packed_graph(
        _PackedEncoder(encoder, batch_size, capacity, dtype, return_prefix),
        width=encoder.layers[0].self_attn.embed_dim,
    )
