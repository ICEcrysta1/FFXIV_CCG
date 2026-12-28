"""在一个 CUDA 核中比较前缀有效位、位置和 token。"""

import torch
import triton
import triton.language as tl


@triton.jit
def _first_mismatch(
    old_tokens, tokens, old_valid, valid, old_positions, positions, lengths,
    old_token_stride, token_stride, old_valid_stride, valid_stride,
    old_position_stride, position_stride, width,
    CHANNELS: tl.constexpr, BLOCK_CHANNELS: tl.constexpr, BLOCK_TOKENS: tl.constexpr,
):
    row = tl.program_id(1)
    column = tl.program_id(0) * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
    present = column < width
    left_valid = tl.load(old_valid + row * old_valid_stride + column, present, False)
    right_valid = tl.load(valid + row * valid_stride + column, present, False)
    left_position = tl.load(old_positions + row * old_position_stride + column, present, 0)
    right_position = tl.load(positions + row * position_stride + column, present, 0)
    candidate = present & left_valid & right_valid & (left_position == right_position)
    channel = tl.arange(0, BLOCK_CHANNELS)
    offsets = column[:, None] * CHANNELS + channel[None, :]
    load = candidate[:, None] & (channel[None, :] < CHANNELS)
    left = tl.load(old_tokens + row * old_token_stride + offsets, load, 0)
    right = tl.load(tokens + row * token_stride + offsets, load, 0)
    equal = tl.min((left == right).to(tl.int32), axis=1) != 0
    mismatch = tl.min(tl.where(candidate & equal, width, tl.minimum(column, width)), axis=0)
    tl.atomic_min(lengths + row, mismatch, mask=mismatch < width, sem="relaxed")


def reusable_lengths(old_tokens, tokens, old_valid, valid, old_positions, positions, width):
    batch_size, _, channels = tokens.shape
    lengths = torch.full((batch_size,), width, dtype=torch.int32, device=tokens.device)
    with torch.cuda.device(tokens.device):
        _first_mismatch[(triton.cdiv(width, 16), batch_size)](
            old_tokens, tokens, old_valid, valid, old_positions, positions, lengths,
            old_tokens.stride(0), tokens.stride(0), old_valid.stride(0), valid.stride(0),
            old_positions.stride(0), positions.stride(0), width,
            channels, triton.next_power_of_2(channels), 16,
        )
    return lengths.long()
