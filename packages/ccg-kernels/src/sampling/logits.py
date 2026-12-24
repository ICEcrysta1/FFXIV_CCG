"""动作头分数限幅、合法动作排序与采样。"""

import torch

from .top_p import apply_top_p


def softcap(logits: torch.Tensor, cap: float) -> torch.Tensor:
    return cap * torch.tanh(logits.float() / cap)


@torch.no_grad()
def topk_hits(logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """按完整动作空间逐标签判断 Top-1、Top-3，兼容多步预测的深度维。"""
    top1 = logits.argmax(dim=-1).eq(targets)
    indices = logits.topk(min(3, logits.shape[-1]), dim=-1).indices
    return top1, indices.eq(targets.unsqueeze(-1)).any(dim=-1)


def sample_action(logits, legal_mask, *, temperature, top_p, generator):
    legal_logits = logits.masked_fill(~legal_mask, float("-inf"))
    order = torch.argsort(legal_logits, descending=True)
    if temperature == 0.0:
        probabilities = torch.softmax(legal_logits, dim=-1)
        selected_index = int(order[0].item())
    else:
        probabilities = torch.softmax(legal_logits / temperature, dim=-1)
        probabilities = apply_top_p(probabilities, order, top_p)
        selected_index = int(torch.multinomial(
            probabilities, 1, generator=generator,
        ).item())
    return selected_index, probabilities, order
