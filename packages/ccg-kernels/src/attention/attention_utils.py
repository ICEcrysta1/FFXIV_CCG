"""注意力投影与头维度整形。"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def project_qkv(attention, values: torch.Tensor):
    """按 MHA 或 grouped-query attention 的权重投影 Q/K/V。"""
    project = getattr(attention, "project_qkv", None)
    if project is not None:
        return project(values)
    if attention.in_proj_weight is None:
        raise RuntimeError("split attention requires packed self-attention projections")
    if attention.training and values.is_cuda and torch.is_autocast_enabled("cuda"):
        # Q 与 KV 头数相同时，标准 MHA 已按 Q/K/V 顺序连续存储权重。
        return F.linear(values, attention.in_proj_weight, attention.in_proj_bias).chunk(3, dim=-1)
    weights = attention.in_proj_weight.chunk(3, dim=0)
    if attention.in_proj_bias is None:
        biases = (None, None, None)
    else:
        biases = attention.in_proj_bias.chunk(3, dim=0)
    return tuple(F.linear(values, weight, bias) for weight, bias in zip(weights, biases))


def kv_head_count(attention) -> int:
    """读取 K/V 头数；标准 MHA 未声明时等于 Q 头数。"""
    return int(getattr(attention, "num_kv_heads", attention.num_heads))


def split_heads(values: torch.Tensor, head_count: int) -> torch.Tensor:
    """将 [batch, tokens, model] 变换为 [batch, heads, tokens, head_dim]。"""
    batch_size, sequence_length, model_dim = values.shape
    head_dim = model_dim // head_count
    return values.reshape(batch_size, sequence_length, head_count, head_dim).transpose(1, 2)


def merge_heads(values: torch.Tensor) -> torch.Tensor:
    """将 [batch, heads, tokens, head_dim] 合并回模型维度。"""
    return values.transpose(1, 2).contiguous().reshape(
        values.shape[0],
        values.shape[2],
        values.shape[1] * values.shape[3],
    )
