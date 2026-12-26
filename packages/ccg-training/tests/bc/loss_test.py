"""训练主损失与可选辅助项的组合边界。"""

from __future__ import annotations

import pytest
from ccg_contracts.training import ValuePreferenceConfig
from ccg_kernels.pytorch.backend import torch
from ccg_training.bc.loss import compose_training_loss


def test_compose_training_loss_with_value_preference():
    output = {
        "logits": torch.tensor([[2.0, 0.0]], requires_grad=True),
    }
    batch = {
        "label_index": torch.tensor([0]),
        "action_values": torch.tensor([[2.0, 1.0]]),
        "action_legal_mask": torch.ones((1, 2), dtype=torch.bool),
    }
    losses = compose_training_loss(
        output,
        batch,
        value_preference=ValuePreferenceConfig(enabled=True, loss_weight=0.5),
    )
    value = losses.auxiliary["value_preference_loss"]
    assert value.item() > 0.0
    assert losses.total.item() == pytest.approx(losses.primary.item() + 0.5 * value.item())
    losses.total.backward()
    assert output["logits"].grad[0, 0] < 0


@pytest.mark.parametrize("config", [ValuePreferenceConfig(), ValuePreferenceConfig(enabled=True, loss_weight=0.0)])
def test_disabled_value_loss_leaves_primary_loss_unchanged(config):
    losses = compose_training_loss(
        {"logits": torch.zeros((1, 2), requires_grad=True)},
        {"label_index": torch.tensor([0])},
        value_preference=config,
    )
    assert losses.total is losses.primary
    assert losses.total.item() == pytest.approx(torch.log(torch.tensor(2.0)).item())
    assert losses.auxiliary["value_preference_loss"].item() == 0.0
