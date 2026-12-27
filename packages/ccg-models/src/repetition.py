"""公共连续重复动作软惩罚策略。"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from ccg_contracts.policy_actions import OGCD_WAIT_ACTION_KEY
from ccg_contracts.repetition import RepetitionConfig


@lru_cache(maxsize=128)
def _action_penalty_indices(
    actions: tuple[str, ...],
    mode: str,
    skills: tuple[str, ...],
):
    """缓存动作到输出索引的静态映射；固定词表索引不分配 tensor。"""
    listed_skills = frozenset(skills)
    positions: dict[str, list[int]] = {}
    for index, key in enumerate(actions):
        penalized = (
            key not in listed_skills if mode == "whitelist" else key in listed_skills
        )
        if key != OGCD_WAIT_ACTION_KEY and penalized:
            positions.setdefault(key, []).append(index)
    return {key: tuple(indices) for key, indices in positions.items()}


def _build_repetition_mask_cpu(batch: dict[str, Any], config: RepetitionConfig):
    """在输入准备阶段解析最近非 wait 动作，输出匹配复用静态查找表。"""
    from ccg_kernels.pytorch.backend import torch

    shape = batch["action_legal_mask"].shape[:2]
    actions = batch.get("action_keys")
    histories = batch.get("history_action_keys")
    if (
        not config.enabled
        or not isinstance(actions, (list, tuple))
        or not isinstance(histories, (list, tuple))
    ):
        return torch.zeros(shape, dtype=torch.bool, device="cpu")
    if len(histories) != len(actions):
        raise ValueError("history_action_keys and action_keys batch lengths differ")
    counts = batch.get("decision_counts", (1,) * len(histories))
    if sum(counts) != shape[0] or any(len(row) != shape[1] for row in actions):
        raise ValueError("action_keys shape must match action_legal_mask")
    row_indices = []
    column_indices = []
    row_index = 0
    for history, action_keys, count in zip(histories, actions, counts, strict=True):
        by_action = _action_penalty_indices(
            tuple(str(key) for key in action_keys), config.mode, config.skills,
        )
        # 连续决策每步只增加一条历史，等待沿用最近的真实动作。
        prefix = len(history) - count + 1
        if prefix < 0:
            raise ValueError("dense decisions exceed the available history")
        last_action = next(
            (str(history[i]) for i in range(prefix - 1, -1, -1) if history[i] != OGCD_WAIT_ACTION_KEY),
            None,
        )
        for step in range(count):
            if step and history[prefix + step - 1] != OGCD_WAIT_ACTION_KEY:
                last_action = str(history[prefix + step - 1])
            indices = by_action.get(last_action, ())
            row_indices.extend([row_index] * len(indices))
            column_indices.extend(indices)
            row_index += 1
    mask = torch.zeros(shape, dtype=torch.bool, device="cpu")
    if column_indices:
        mask[row_indices, column_indices] = True
    return mask


def prepare_repetition_penalty(
    batch: dict[str, Any],
    config: RepetitionConfig,
) -> dict[str, Any]:
    """为完成历史截断的 batch 缓存惩罚 mask，随后与其他输入一起搬运。

    mask 是当前动作元数据和策略的快照；改变输入后应重新调用本函数。
    不修改调用方 batch，也不将运行期 mask 写入 checkpoint 或数据缓存。
    """
    if not config.enabled:
        return batch
    return {
        **batch,
        "repetition_penalty_mask": _build_repetition_mask_cpu(batch, config),
        "repetition_penalty_config": config,
    }


def build_repetition_penalty_mask(
    batch: dict[str, Any],
    config: RepetitionConfig,
    *,
    device,
):
    """返回 `[batch, action]` 的连续重复输出掩码。"""
    from ccg_kernels.pytorch.backend import torch

    mask = batch.get("repetition_penalty_mask")
    if isinstance(mask, torch.Tensor) and batch.get("repetition_penalty_config") == config:
        if mask.shape != batch["action_legal_mask"].shape or mask.dtype != torch.bool:
            raise ValueError(
                "repetition_penalty_mask must be boolean and match action_legal_mask"
            )
        return mask.to(device=device)
    # 独立推理/旧调用方仍可直接传字符串元数据，共用同一策略实现。
    return _build_repetition_mask_cpu(batch, config).to(device=device)


def apply_repetition_penalty(logits, batch: dict[str, Any], config: RepetitionConfig):
    """对不允许连续重复的输出动作降低 logits，不改变其合法性。"""
    if not config.enabled:
        return logits
    mask = build_repetition_penalty_mask(batch, config, device=logits.device)
    return logits - mask.to(dtype=logits.dtype) * config.penalty
