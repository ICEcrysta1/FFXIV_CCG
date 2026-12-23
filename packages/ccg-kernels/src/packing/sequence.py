"""场景、动作和死亡标记的序列布局与变长注意力输入压紧。"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def build_position_ids(*, prefix_valid: torch.Tensor) -> torch.Tensor:
    """压紧后的有效前缀连续编号，补齐位置为零，当前状态接在有效前缀之后。"""
    prefix_counts = prefix_valid.to(torch.long).sum(dim=1)
    positions = prefix_valid.to(torch.long).cumsum(dim=1) - 1
    positions = positions.masked_fill(~prefix_valid, 0)
    return torch.cat((positions, prefix_counts[:, None]), dim=1)


def source_layout(scene_mask, history_mask, dead_positions, dead_mask):
    """分别计算场景、动作对和离散死亡的压紧位置，保持同边界标记原顺序。"""
    batch_size = scene_mask.shape[0]
    scene_counts = scene_mask.to(torch.long).sum(dim=1)
    action_indices = history_mask.to(torch.long).cumsum(dim=1) - 1
    dead_before = ((dead_positions[:, None, :] <= action_indices[:, :, None]) & dead_mask[:, None, :]).sum(dim=-1)
    state_positions = scene_counts[:, None] + 2 * action_indices + dead_before
    action_positions = torch.stack((state_positions, state_positions + 1), dim=-1).reshape(batch_size, -1)
    marker_positions = scene_counts[:, None] + 2 * dead_positions + dead_mask.to(torch.long).cumsum(dim=1) - 1
    valid = torch.cat((scene_mask, history_mask.repeat_interleave(2, dim=1), dead_mask), dim=1)
    positions = torch.cat((scene_mask.to(torch.long).cumsum(dim=1) - 1, action_positions, marker_positions), dim=1)
    return valid, positions.masked_fill(~valid, 0).to(torch.long)


def sequence_offsets(lengths: torch.Tensor) -> torch.Tensor:
    """变长注意力以 int32 存储包含零起点的序列边界。"""
    return F.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))


def pack_tokens(tokens, position_ids, valid, count):
    # 普通输入的当前状态位于补齐区之后，按 valid 收集并保留原有位置编号。
    lengths = valid.sum(dim=1, dtype=torch.int32)
    cu = sequence_offsets(lengths)
    if count is None:
        indices = valid.flatten().nonzero().flatten()
    else:
        torch._assert_async(cu[-1] == count, "packed token count does not match the valid mask")
        indices = torch.nonzero_static(valid.flatten(), size=count).flatten()
    tokens = tokens.flatten(0, 1).index_select(0, indices).unsqueeze(0)
    position_ids = position_ids.flatten().index_select(0, indices).unsqueeze(0)
    return tokens, position_ids, cu
