"""原始状态的 FP32 差分和前驱缺失处理。"""

from __future__ import annotations

import torch


def raw_state_delta(
    values: torch.Tensor,
    nulls: torch.Tensor,
    previous_values: torch.Tensor | None = None,
    previous_nulls: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """已知前驱求差；没有前驱或前驱缺失时保留 ABS 并显式标记 reset。"""
    validate_raw_state(values, nulls)
    if (previous_values is None) != (previous_nulls is None):
        raise ValueError("previous_values and previous_nulls must be provided together")
    known = ~nulls
    if previous_values is None:
        return values.masked_fill(nulls, 0.0), known
    validate_raw_state(previous_values, previous_nulls)
    if previous_values.shape != values.shape or previous_values.device != values.device:
        raise ValueError("previous state must have the same shape and device")
    reset = known & previous_nulls
    delta = torch.where(reset, values, values - previous_values)
    return delta.masked_fill(nulls, 0.0), reset


def raw_history_delta(values: torch.Tensor, nulls: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """相邻历史逐行差分，窗口首行没有前驱。"""
    return raw_state_delta(
        values, nulls,
        torch.cat((torch.zeros_like(values[:1]), values[:-1])),
        torch.cat((torch.ones_like(nulls[:1]), nulls[:-1])),
    )


def validate_raw_state(values: torch.Tensor, nulls: torch.Tensor) -> None:
    if values.dtype != torch.float32:
        raise ValueError("raw state values must remain FP32 before context encoding")
    if nulls.dtype != torch.bool or nulls.shape != values.shape or nulls.device != values.device:
        raise ValueError("raw state null masks must be boolean with matching shape and device")
