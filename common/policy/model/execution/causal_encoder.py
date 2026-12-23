"""单一因果序列的共享 Transformer 执行路径。"""

from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint

from ..attention.attention_masks import SegmentAttentionMask, build_segment_mask
from ..attention.attention_utils import (
    finish_layer,
    kv_head_count,
    normalize_qk,
    project_qkv,
    rotate_qk,
    split_heads,
)
from ..attention.attention_variants import run_head_attention


def _rotate_normalize_qk(rotary, query_heads, key_heads, position_ids, cosine_sine, scale):
    query_heads, key_heads = rotate_qk(
        rotary, query_heads, key_heads, position_ids, position_ids, cosine_sine,
    )
    # 只归一化本次投影的新 K，缓存中的 K 已经归一化。
    return normalize_qk(query_heads, key_heads, scale=scale)


@torch.compile(fullgraph=True, dynamic=True, options={"emulate_precision_casts": True})
def _compiled_rotate_normalize_qk(rotary, query_heads, key_heads, position_ids, cosine_sine, scale):
    # 变长注意力需要与 V 同精度，直接在归一化核中写回，省去两次 FP32 中间写入。
    q, k = _rotate_normalize_qk(rotary, query_heads, key_heads, position_ids, cosine_sine, scale)
    return q.to(query_heads.dtype), k.to(key_heads.dtype)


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
    """编码完整序列或新增因果后缀，返回残差流、新 K/V、注意力和下个 pre。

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
        rotate_normalize = _compiled_rotate_normalize_qk if packed else _rotate_normalize_qk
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
        return attended, key_heads, value_heads, weights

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


def _can_pack(encoder, device, dtype):
    attention = encoder.layers[0].self_attn
    if device.type != "cuda" or not torch.backends.cuda.flash_sdp_enabled() or attention.dropout >= 1.0:
        return False
    # 按当前设备的训练后端选择可用头宽。只需张量元数据，捕获和动态路径共用。
    width = encoder.rotary_position_encoding.head_dim
    q = torch.empty((1, attention.num_heads, 1, width), dtype=dtype, device=device, requires_grad=True)
    k = q[:, :kv_head_count(attention)]
    params = torch.backends.cuda.SDPAParams(q, k, k, None, attention.dropout, True, True)
    return torch.backends.cuda.can_use_flash_attention(params)


def run_causal_encoder(
    encoder,
    encoded: dict[str, torch.Tensor],
    *,
    collect_layer_hidden: bool = False,
    collect_attention: bool = False,
    force_explicit_mask: bool = False,
    current_only: bool = False,
    training_graph=None,
):
    """按样本做因果编码，current_only 只返回各样本末尾的当前状态。"""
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
    if (
        current_only and encoder.training and not collect_layer_hidden and not force_explicit_mask
        and tokens.is_cuda and torch.is_autocast_enabled("cuda")
        and not torch.jit.is_tracing() and not torch.onnx.is_in_onnx_export()
        and (cu is not None or _can_pack(encoder, tokens.device, torch.get_autocast_dtype("cuda")))
    ):
        if cu is None:
            # 普通输入的当前状态位于补齐区之后，按 valid 收集并保留原有位置编号。
            lengths = valid.sum(dim=1, dtype=torch.int32)
            cu = torch.nn.functional.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
            count = encoded.get("_packed_count")
            if count is None:
                indices = valid.flatten().nonzero().flatten()
            else:
                torch._assert_async(cu[-1] == count, "packed token count does not match the valid mask")
                indices = torch.nonzero_static(valid.flatten(), size=count).flatten()
            tokens = tokens.flatten(0, 1).index_select(0, indices).unsqueeze(0)
            position_ids = position_ids.flatten().index_select(0, indices).unsqueeze(0)
        else:
            # BC 输入投影前已压紧，只需复用样本边界。
            if tokens.shape[0] != 1 or cu.shape != (valid.shape[0] + 1,):
                raise ValueError("packed input must provide one boundary per sample")
        if training_graph is not None and torch.is_grad_enabled():
            result = training_graph(tokens, position_ids, cu)
            if result is not None:
                return result, (), ()
        mask = SegmentAttentionMask(None, None, None, True, cu_seqlens=cu, max_seqlen=valid.shape[1])
        readout = cu[1:] - 1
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
    return _run_encoder_layers(
        encoder, tokens, position_ids, mask, readout, valid=valid, current_only=current_only,
        collect_layer_hidden=collect_layer_hidden,
        collect_attention=collect_attention, force_explicit_mask=force_explicit_mask,
    )


def _run_encoder_layers(encoder, tokens, position_ids, mask, readout, *, valid=None, current_only=True,
                        collect_layer_hidden=False, collect_attention=False, force_explicit_mask=False,
                        recompute_gate=False):
    rotary = encoder.rotary_position_encoding
    residual = getattr(encoder, "attention_residual", None)
    residual_mix = getattr(encoder, "residual_mix", None)
    rotary_cosine_sine = rotary._cos_sin(position_ids)
    if readout is not None:
        rotary_cosine_sine = tuple(t.to(torch.get_autocast_dtype("cuda")) for t in rotary_cosine_sine)

    hidden, pre_mix, sources = initialize_encoder_state(encoder, tokens)
    layer_hidden, attentions = [], []
    for index, layer in enumerate(encoder.layers):
        hidden, _, _, attention, pre_mix = run_causal_layer(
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
    return hidden, tuple(layer_hidden), tuple(attentions)


class _PackedEncoder(torch.nn.Module):
    """仅捕获固定形状的训练主干，输入编码、损失和优化器仍逐批执行。"""

    def __init__(self, encoder, batch_size, capacity, dtype):
        super().__init__()
        self.encoder = encoder
        self.capacity = capacity
        self.dtype = dtype
        self.batch_size = batch_size

    def forward(self, tokens, positions, cu):
        # 将补齐区划为独立序列，绝不延长最后一条样本，也不参与读出。
        readout = cu[1:] - 1
        tail = torch.arange(1, self.batch_size + 1, dtype=cu.dtype, device=cu.device)
        ends = (cu[-1] + tail * self.capacity).clamp_max(tokens.shape[1])
        mask = SegmentAttentionMask(None, None, None, True, torch.cat((cu, ends)), self.capacity)
        with torch.autocast("cuda", dtype=self.dtype, cache_enabled=False):
            return _run_encoder_layers(
                self.encoder, tokens, positions, mask, readout,
                recompute_gate=tokens.shape[1] == self.batch_size * self.capacity,
            )[0]


def capture_training_graph(encoder, batch_size, capacity, dtype):
    """按有效 token 总数捕获 BC 前反向。每批必须在下一次重放前完成反向。"""
    device = next(encoder.parameters()).device
    if not _can_pack(encoder, device, dtype):
        return None
    width = encoder.layers[0].self_attn.embed_dim
    module = _PackedEncoder(encoder, batch_size, capacity, dtype)
    names, parameters = zip(*module.named_parameters(), strict=True)

    def run(tokens, positions, cu, *weights):
        return torch.func.functional_call(module, dict(zip(names, weights, strict=True)), (tokens, positions, cu))

    graphs = {}
    # 每批只选一张图，完成反向再进入下一批，最大档先捕获，后续复用临时显存。
    pool = torch.cuda.graph_pool_handle()
    # 半满附近按容量的 1/64 分档，尾批单独用小档，满长档重算门控以限制峰值。
    bins = (6, 12, 20, 24, 26, *range(28, 41), 42, 44, 48, 64)
    for length in sorted({capacity * n // 64 for n in bins}, reverse=True):
        if not length or torch.cuda.mem_get_info(device)[0] < torch.cuda.max_memory_allocated(device):
            break
        size = length * batch_size
        tokens = torch.randn(1, size, width, device=device, requires_grad=True)
        positions = torch.arange(size, device=device).remainder(length).unsqueeze(0)
        cu = torch.arange(batch_size + 1, device=device, dtype=torch.int32) * length
        # 共享权重存储，捕获流只保留自己的梯度节点，训练流每步向原参数回传。
        views = tuple(p.detach().requires_grad_(p.requires_grad) for p in parameters)
        torch.autograd.grad(run(tokens, positions, cu, *views).sum(), (tokens, *views))
        graphs[size] = torch.cuda.make_graphed_callables(
            run, (tokens, positions, cu, *views), num_warmup_iters=0, pool=pool,
        )

    def replay(tokens, positions, cu):
        actual = cu.numel() - 1
        if actual > batch_size or torch.get_autocast_dtype("cuda") != dtype:
            return None
        for size, graph in reversed(graphs.items()):
            padding = size - tokens.shape[1]
            if padding >= batch_size - actual:
                if actual < batch_size:
                    # 尾批每个空位补一条独立的单 token 序列，读出后丢弃。
                    ends = torch.arange(tokens.shape[1] + 1, tokens.shape[1] + batch_size - actual + 1,
                                        device=cu.device, dtype=cu.dtype)
                    cu = torch.cat((cu, ends))
                return graph(
                    torch.nn.functional.pad(tokens, (0, 0, 0, padding)),
                    torch.nn.functional.pad(positions, (0, padding)), cu, *parameters,
                )[:actual]
        return None

    return replay
