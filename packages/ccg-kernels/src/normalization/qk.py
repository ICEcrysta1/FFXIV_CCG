"""RoPE 后逐头归一化及变长注意力的融合路径。"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def normalize_qk(
    query_heads: torch.Tensor,
    key_heads: torch.Tensor,
    *,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """对 RoPE 后的 Q/K 逐 head 做无参数 RMSNorm，再乘同一个固定尺度。"""
    return (
        F.rms_norm(query_heads, (query_heads.shape[-1],), eps=None) * scale,
        F.rms_norm(key_heads, (key_heads.shape[-1],), eps=None) * scale,
    )


def rotate_normalize_qk(rotary, query_heads, key_heads, position_ids, cosine_sine, scale):
    query_heads, key_heads = rotary(
        query_heads, key_heads, position_ids, position_ids, cosine_sine,
    )
    # 只归一化本次投影的新 K，缓存中的 K 已经归一化。
    return normalize_qk(query_heads, key_heads, scale=scale)


@torch.compile(fullgraph=True, dynamic=True, options={"emulate_precision_casts": True})
def compiled_rotate_normalize_qk(rotary, query_heads, key_heads, position_ids, cosine_sine, scale):
    # 变长注意力需要与 V 同精度，直接在归一化核中写回，省去两次 FP32 中间写入。
    q, k = rotate_normalize_qk(rotary, query_heads, key_heads, position_ids, cosine_sine, scale)
    return q.to(query_heads.dtype), k.to(key_heads.dtype)
