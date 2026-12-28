"""状态 canonical 原料的唯一 reader，以及基础编码与冻结技能表的唯一装配。"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from ccg_contracts.output import SKILL_STATE_FIELDS
from ccg_contracts.schema import StateFeatureLayout


@dataclass(frozen=True)
class StateTokenTensors:
    base_values: object
    base_null_mask: object
    skill_state: object


def validate_state_feature_keys(state_context: Mapping[str, object], layout: StateFeatureLayout) -> None:
    """布局检查可独立复用；只核验历史元数据时不分配空 tensor。"""
    if not isinstance(state_context, Mapping):
        raise TypeError("state context must be a mapping")
    for group in layout.groups:
        keys = state_context.get(group.feature_keys_field)
        if not isinstance(keys, (list, tuple)) or tuple(keys) != group.feature_keys:
            raise ValueError(f"state feature keys mismatch: {group.group_key}")


def read_state_tokens(state_context: Mapping[str, object], layout: StateFeatureLayout) -> StateTokenTensors:
    """统一拒绝错序、非有限 FP32、未知请求时间及非法技能状态。"""
    validate_state_feature_keys(state_context, layout)
    return state_token_tensors(state_context.get("tokens"), layout)


def state_token_tensors(tokens, layout: StateFeatureLayout, *, device=None) -> StateTokenTensors:
    """已校验列顺序后，批量读取原始 FP32 状态行。"""
    from ccg_kernels.pytorch.backend import torch

    if not isinstance(tokens, (list, tuple)):
        raise TypeError("state context tokens must be a list")
    base_groups = layout.base_groups
    skill_group, = layout.skill_state_groups
    skill_width = len(skill_group.feature_keys)
    skill_stride = len(SKILL_STATE_FIELDS)
    available_index = SKILL_STATE_FIELDS.index("available")
    charges_index = SKILL_STATE_FIELDS.index("current_charges")
    time_index = layout.request_time_index
    values, nulls, skill_states = [], [], []
    for token in tokens:
        if not isinstance(token, Mapping):
            raise TypeError("state token must be a mapping")
        row, missing, skills = [], [], []
        for group in base_groups:
            items = token.get(group.group_key)
            if not isinstance(items, (list, tuple)) or len(items) != len(group.feature_keys):
                raise ValueError(f"state group width mismatch: {group.group_key}")
            for item in items:
                if item is None:
                    numeric = 0.0
                else:
                    if type(item) is float:
                        numeric = item
                    elif not isinstance(item, (bool, int, float)):
                        raise ValueError("state values must contain finite numbers or null")
                    else:
                        try:
                            numeric = float(item)
                        except (ValueError, OverflowError) as exc:
                            raise ValueError("state values must contain finite numbers or null") from exc
                    if not math.isfinite(numeric):
                        raise ValueError("state values must contain finite numbers or null")
                row.append(numeric)
                missing.append(item is None)

        items = token.get(skill_group.group_key)
        if not isinstance(items, (list, tuple)) or len(items) != skill_width:
            raise ValueError(f"state group width mismatch: {skill_group.group_key}")
        for item in items:
            if type(item) is float:
                numeric = item
            elif isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ValueError("skill state must contain finite non-negative numbers without nulls")
            else:
                try:
                    numeric = float(item)
                except (ValueError, OverflowError) as exc:
                    raise ValueError("skill state must contain finite non-negative numbers without nulls") from exc
            if not math.isfinite(numeric) or numeric < 0:
                raise ValueError("skill state must contain finite non-negative numbers without nulls")
            skills.append(numeric)
        if any(value not in (0.0, 1.0) for value in skills[available_index::skill_stride]):
            raise ValueError("skill availability must contain numeric 0/1")
        if any(not value.is_integer() for value in skills[charges_index::skill_stride]):
            raise ValueError("skill current_charges must contain whole numbers")
        if missing[time_index]:
            raise ValueError("request_state.time_seconds must be known and finite")
        values.append(row)
        nulls.append(missing)
        skill_states.append(skills)
    base = torch.tensor(values, dtype=torch.float32, device=device).reshape(len(tokens), layout.base_state_dim)
    if not bool(torch.isfinite(base).all()):
        raise ValueError("state values must remain finite after conversion to FP32")
    skill_state = torch.tensor(skill_states, dtype=torch.float32, device=device).reshape(len(tokens), skill_width)
    if not bool(torch.isfinite(skill_state).all()):
        raise ValueError("skill state must remain finite after conversion to FP32")
    return StateTokenTensors(
        base,
        torch.tensor(nulls, dtype=torch.bool, device=device).reshape(len(tokens), layout.base_state_dim),
        skill_state,
    )


def assemble_state_inputs(encoded_base_values, skill_state, history_mask, layout: StateFeatureLayout):
    """技能状态保持绝对数值，和已编码基础值拼入同一个 S-Emb。"""
    from ccg_kernels.pytorch.backend import torch

    if encoded_base_values.dtype != torch.float32 or encoded_base_values.shape[-1] != layout.base_state_dim:
        raise ValueError("encoded base states must be FP32 with the layout base width")
    if (skill_state.dtype != torch.float32 or skill_state.device != encoded_base_values.device
            or skill_state.shape != (*encoded_base_values.shape[:-1], layout.skill_state_dim)):
        raise ValueError("skill state must be FP32 and aligned with base state rows")
    combined = torch.cat((encoded_base_values, skill_state), dim=-1)
    if history_mask is not None:
        if history_mask.dtype != torch.bool or history_mask.shape != combined.shape[:-1]:
            raise ValueError("history mask must match assembled state rows")
        combined.masked_fill_(~history_mask[..., None], 0.0)
    return combined
