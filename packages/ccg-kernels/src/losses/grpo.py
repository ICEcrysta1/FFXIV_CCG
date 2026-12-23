"""GRPO 组内优势、裁剪策略损失和分布统计。"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from ..sampling.top_p import LOG_PROB_EPSILON, apply_top_p

ADVANTAGE_EPSILON = 1e-4


def compute_baseline_relative_advantages(
    reward_deltas: Sequence[Sequence[float]],
    *,
    scale_floor_ratio: float = 0.1,
    advantage_clip: float = 5.0,
) -> tuple[torch.Tensor, ...]:
    """按贪心零点计算优势，保留高于/低于基准的正负号。

    组内标准差只负责反映相对离散程度；当采样结果几乎相同时，使用
    奖励绝对量级的相对下限并限制最终优势，避免小方差把梯度放大到失真。
    """
    if not reward_deltas:
        raise ValueError("GRPO requires at least one prompt group")
    if scale_floor_ratio < 0.0:
        raise ValueError("scale_floor_ratio must be >= 0")
    if advantage_clip <= 0.0:
        raise ValueError("advantage_clip must be > 0")
    result: list[torch.Tensor] = []
    for group in reward_deltas:
        if not group:
            raise ValueError("GRPO reward group must not be empty")
        values = torch.tensor(tuple(float(value) for value in group), dtype=torch.float32)
        std_scale = values.std(unbiased=False)
        relative_scale_floor = values.abs().mean() * float(scale_floor_ratio)
        scale = torch.maximum(std_scale, relative_scale_floor).clamp_min(
            ADVANTAGE_EPSILON
        )
        result.append((values / scale).clamp(-float(advantage_clip), float(advantage_clip)))
    return tuple(result)


def clipped_policy_loss(
    logits: torch.Tensor,
    legal_mask: torch.Tensor,
    *,
    action_indices: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    temperature: float,
    top_p: float,
    clip_low: float,
    clip_high: float,
    kl_coefficient: float,
    diagnostics: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    masked_logits = logits.masked_fill(~legal_mask, float("-inf"))
    scaled_logits = masked_logits / temperature
    probabilities = torch.softmax(scaled_logits, dim=-1)
    if top_p < 1.0:
        order = torch.argsort(masked_logits, descending=True)
        probabilities = apply_top_p(probabilities, order, top_p, selected_indices=action_indices)
    selected = probabilities.gather(1, action_indices.unsqueeze(1)).squeeze(1)
    new_logprobs = torch.log(selected.clamp_min(LOG_PROB_EPSILON))

    ratio = torch.exp(new_logprobs - old_logprobs)
    clipped_ratio = ratio.clamp(1.0 - clip_low, 1.0 + clip_high)
    unclipped = ratio * advantages
    clipped = clipped_ratio * advantages
    surrogate = torch.minimum(unclipped, clipped)
    policy_loss = -surrogate.mean()

    log_ratio_ref_to_policy = old_logprobs - new_logprobs
    kl = torch.expm1(log_ratio_ref_to_policy) - log_ratio_ref_to_policy
    loss = policy_loss + kl_coefficient * kl.mean()

    positive_probabilities = probabilities.clamp_min(LOG_PROB_EPSILON)
    entropy = -(
        probabilities * torch.log(positive_probabilities)
    ).sum(dim=-1)
    clipped_fraction = (
        (ratio < 1.0 - clip_low) | (ratio > 1.0 + clip_high)
    ).float()
    if diagnostics is not None:
        # 复用损失的同一次前向；行为分布只保留合法动作，所有数据均脱离计算图。
        diagnostics.update({
            "policy/legal_logits": logits.detach()[legal_mask],
            "policy/legal_probabilities": probabilities.detach()[legal_mask],
            "policy/selected_probability": selected.detach(),
            "policy/ratio": ratio.detach(),
            "policy/kl": kl.detach(),
            "policy/entropy": entropy.detach(),
            "rollout/advantages": advantages.detach(),
            "rollout/old_logprob": old_logprobs.detach(),
            "rollout/action_index": action_indices.detach(),
        })
    return loss, {
        "loss": loss.detach(),
        "policy_loss": policy_loss.detach(),
        "kl": kl.detach().mean(),
        "entropy": entropy.detach().mean(),
        "clip_fraction": clipped_fraction.detach().mean(),
        "mean_ratio": ratio.detach().mean(),
    }
