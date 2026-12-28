"""动作头分数限幅与分类准确率。"""

import torch


def softcap(logits: torch.Tensor, cap: float) -> torch.Tensor:
    return cap * torch.tanh(logits.float() / cap)


@torch.no_grad()
def topk_hits(logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """按完整动作空间逐标签判断 Top-1、Top-3，兼容多步预测的深度维。"""
    top1 = logits.argmax(dim=-1).eq(targets)
    indices = logits.topk(min(3, logits.shape[-1]), dim=-1).indices
    return top1, indices.eq(targets.unsqueeze(-1)).any(dim=-1)
