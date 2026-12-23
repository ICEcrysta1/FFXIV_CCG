"""回放采样与策略更新共享的 top-p 截断。"""

import torch

LOG_PROB_EPSILON = 1e-12


def apply_top_p(
    probabilities: torch.Tensor,
    order: torch.Tensor,
    top_p: float,
    *,
    selected_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """支持单行和批量分布，策略更新时保留已采样动作以计算概率比。"""
    if top_p >= 1.0:
        return probabilities
    sorted_probabilities = probabilities.gather(-1, order)
    cumulative = sorted_probabilities.cumsum(dim=-1)
    keep_sorted = torch.ones_like(sorted_probabilities, dtype=torch.bool)
    keep_sorted[..., 1:] = cumulative[..., :-1] < top_p
    keep = torch.zeros_like(keep_sorted)
    keep.scatter_(-1, order, keep_sorted)
    if selected_indices is not None:
        keep.scatter_(-1, selected_indices.unsqueeze(-1), True)
    filtered = probabilities * keep
    return filtered / filtered.sum(dim=-1, keepdim=True).clamp_min(LOG_PROB_EPSILON)
