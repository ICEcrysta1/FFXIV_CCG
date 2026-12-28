"""推理时逐行复用场景和历史的因果 K/V。"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..attention.attention_masks import build_segment_mask
from ..causal.encoder import run_causal_layer
from ..cuda_graph.kv_cache import SuffixGraph


@dataclass
class TransformerKVCache:
    """每行只保留稳定的场景和历史，不缓存当前请求状态。"""

    prefix_tokens: torch.Tensor
    prefix_valid: torch.Tensor
    prefix_position_ids: torch.Tensor
    key_cache: tuple[torch.Tensor, ...]
    value_cache: tuple[torch.Tensor, ...]
    graph: SuffixGraph | None = None

    @classmethod
    def from_rows(cls, rows: list[tuple[TransformerKVCache, int] | None]) -> TransformerKVCache | None:
        """按请求顺序取缓存行，未缓存的行留空。"""
        previous = next((row[0] for row in rows if row is not None), None)
        if previous is None:
            return None
        indices = None
        if all(row is not None and row[0] is previous for row in rows):
            if previous.prefix_valid.shape[0] == len(rows) and all(row[1] == i for i, row in enumerate(rows)):
                return previous
            # 一批轨迹中有成员结束或重排时，每层只需一次整批选行。
            indices = torch.tensor([row[1] for row in rows], device=previous.prefix_valid.device)
        width = max(row[0].prefix_valid.shape[1] for row in rows if row is not None)

        def gather(get, axis=1):
            template = get(previous)
            if indices is not None:
                return template.index_select(0, indices)
            shape = list(template.shape)
            shape[0], shape[axis] = len(rows), width
            merged = template.new_zeros(shape)
            for i, row in enumerate(rows):
                if row is not None:
                    cache, source_row = row
                    source = get(cache)
                    merged.narrow(axis, 0, source.shape[axis])[i].copy_(source[source_row])
            return merged

        def layers(name):
            return tuple(gather(lambda cache, i=i: getattr(cache, name)[i], 2)
                         for i in range(len(previous.key_cache)))

        graph = previous.graph
        return cls(
            gather(lambda cache: cache.prefix_tokens),
            gather(lambda cache: cache.prefix_valid),
            gather(lambda cache: cache.prefix_position_ids),
            layers("key_cache"), layers("value_cache"),
            graph if graph is not None and graph.tokens.shape[0] >= len(rows) else None,
        )

    def reusable_lengths(self, tokens, valid, positions):
        """输入编码器将每行前缀左对齐，首个空位或不匹配的位置终止复用。"""
        width = min(self.prefix_valid.shape[1], valid.shape[1])
        if (
            width and tokens.shape[0] and tokens.shape[-1]
            and tokens.is_cuda and tokens.dtype == self.prefix_tokens.dtype == torch.float32
            and self.prefix_tokens.shape[0] == tokens.shape[0]
            and self.prefix_tokens.shape[-1] == tokens.shape[-1]
            and min(self.prefix_tokens.shape[1], tokens.shape[1]) >= width
            and self.prefix_tokens.stride()[1:] == tokens.stride()[1:] == (tokens.shape[-1], 1)
            and self.prefix_tokens.device == tokens.device
            and all(
                tensor.ndim == 2 and tensor.shape[0] == tokens.shape[0] and tensor.shape[1] >= width
                and tensor.device == tokens.device and tensor.dtype == dtype and tensor.stride(1) == 1
                for tensor, dtype in (
                    (self.prefix_valid, torch.bool), (valid, torch.bool),
                    (self.prefix_position_ids, torch.long), (positions, torch.long),
                )
            )
        ):
            from torch.utils._triton import has_triton

            if has_triton():
                from .prefix_cuda import reusable_lengths

                return reusable_lengths(
                    self.prefix_tokens, tokens, self.prefix_valid, valid, self.prefix_position_ids, positions, width,
                )
        matches = (
            self.prefix_valid[:, :width] & valid[:, :width]
            & (self.prefix_position_ids[:, :width] == positions[:, :width])
            & (self.prefix_tokens[:, :width] == tokens[:, :width]).all(dim=-1)
        )
        columns = torch.arange(width, device=tokens.device)
        return torch.where(matches, width, columns).amin(dim=1)


def encode_with_kv_cache(encoder, encoded, cache=None, *, capacity=None):
    """每行的新增历史与当前状态共用一次因果前向，补齐位置不进入可见前缀。"""
    rotary = getattr(encoder, "rotary_position_encoding", None)
    if rotary is None:
        raise ValueError("encoder is missing the required RotaryPositionEncoding module")
    tokens, positions = encoded["tokens"], encoded["position_ids"]
    valid = encoded["prefix_valid"]
    batch_size, width = valid.shape
    device = tokens.device.type
    dtype = torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else tokens.dtype
    if cache is not None and (
        cache.prefix_tokens.shape[0] != batch_size or not cache.prefix_valid.shape[1] or not width
        or cache.prefix_tokens.device != tokens.device or cache.value_cache[0].dtype != dtype
    ):
        cache = None
    graph = None if cache is None else cache.graph
    if cache is None:
        hidden, keys, values = _encode_suffix(encoder, tokens, positions, encoded["valid"])
        keys = tuple(k[:, :, :-1] for k in keys)
        values = tuple(v[:, :, :-1] for v in values)
    else:
        reuse = cache.reusable_lengths(tokens, valid, positions)
        pending = valid.sum(dim=1) - reuse
        # 批内仅同步一次最长后缀。每行旧前缀和新增段分别补齐，当前状态始终在最右侧。
        suffix_width = int(pending.max())
        old_width = cache.prefix_valid.shape[1]
        steps = torch.arange(suffix_width, device=tokens.device)
        fresh = steps < pending[:, None]
        columns = (reuse[:, None] + steps).masked_fill(~fresh, 0)
        columns = torch.cat((columns, columns.new_full((batch_size, 1), width)), dim=1)
        queries = tokens.gather(1, columns[..., None].expand(-1, -1, tokens.shape[-1]))
        retained = torch.arange(old_width, device=tokens.device) < reuse[:, None]
        visible = torch.cat((retained, fresh, encoded["valid"][:, -1:]), dim=1)
        query_positions = positions.gather(1, columns)
        # 常规推进只追加一对历史状态和动作。重锚、死亡和场景变化走同一前向的变长路径。
        if suffix_width == 2 and tokens.is_cuda and capacity is not None and torch.is_inference_mode_enabled():
            if graph is None:
                graph = SuffixGraph(_encode_suffix, encoder, queries, query_positions, cache, capacity)
            hidden, keys, values = graph.replay(queries, query_positions, visible, cache)
            old_width = graph.capacity
        else:
            hidden, keys, values = _encode_suffix(
                encoder, queries, query_positions, visible, cache.key_cache, cache.value_cache,
            )

        # 从 [旧前缀 | 新增段 | 当前状态] 恢复每行的连续前缀，下一步可直接匹配。
        dest = torch.arange(width, device=tokens.device)
        source = torch.where(dest < reuse[:, None], dest, dest - reuse[:, None] + old_width)
        source = source.masked_fill(~valid, 0)[:, None, :, None]

        def compact(x):
            return x.gather(2, source.expand(-1, x.shape[1], -1, x.shape[3]))

        keys = tuple(map(compact, keys))
        values = tuple(map(compact, values))

    return hidden, TransformerKVCache(
        tokens[:, :-1].detach().clone(), valid.clone(), positions[:, :-1].clone(), keys, values, graph,
    )


def _encode_suffix(encoder, tokens, positions, visible, cached_keys=(), cached_values=()):
    rotary = encoder.rotary_position_encoding
    cos_sin = rotary._cos_sin(positions)
    offset = visible.shape[1] - tokens.shape[1]
    # 所有旧列都在新增段之前，每行实际复用的长度由 visible 限制。
    mask = build_segment_mask(
        visible, query_count=tokens.shape[1], key_count=visible.shape[1],
        causal=True, causal_offset=offset, force_explicit_mask=True,
    )
    residual_mix = encoder.residual_mix
    hidden, pre_mix = residual_mix[0].expand(tokens)
    current = torch.arange(tokens.shape[1] - 1, tokens.shape[1], device=tokens.device)
    keys, values = [], []
    for index, layer in enumerate(encoder.layers):
        hidden, key, value, _, pre_mix = run_causal_layer(
            layer, hidden, key_valid=visible, position_ids=positions,
            rotary_position_encoding=rotary, rotary_cosine_sine=cos_sin,
            existing_key=cached_keys[index] if cached_keys else None,
            existing_value=cached_values[index] if cached_values else None,
            existing_length=offset, segment_mask=mask,
            residual_mix=residual_mix, pre_mix=pre_mix, layer_index=index,
            initial_tokens=tokens if index == 0 else None,
            readout_indices=current if index == len(encoder.layers) - 1 else None,
        )
        keys.append(key)
        values.append(value)
    return residual_mix[0].collapse(hidden, pre_mix, encoder.norm), keys, values
