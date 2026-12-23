"""模型 AdamW 更新及低精度参数的主权重选择。"""

from __future__ import annotations

import torch
from torch import nn

from ..master_weights.optimizer import LOW_PRECISION_DTYPES, FP32MasterOptimizer


def build_adamw(model: nn.Module, *, learning_rate: float, weight_decay: float) -> torch.optim.Optimizer:
    named_parameters = list(model.named_parameters())
    if any(parameter.dtype in LOW_PRECISION_DTYPES for _, parameter in named_parameters):
        return FP32MasterOptimizer(
            [{
                "params": [parameter for _, parameter in named_parameters],
                "param_names": [name for name, _ in named_parameters],
                "optimizer_name": "adamw",
            }],
            lambda groups: torch.optim.AdamW(
                groups, lr=learning_rate, weight_decay=weight_decay,
            ),
        )
    return torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay,
    )
