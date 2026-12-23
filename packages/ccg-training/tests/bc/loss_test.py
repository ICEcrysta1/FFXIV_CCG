"""训练主损失与可选辅助项的组合边界。"""

from __future__ import annotations

import pytest
from ccg_config.action_quality import (
    ActionQualityLossConfig,
)
from ccg_config.training import ValuePreferenceConfig
from ccg_kernels.pytorch.backend import torch
from ccg_training.bc.loss import (
    AuxiliaryLoss,
    compose_training_loss,
    configured_auxiliary_losses,
)


def test_auxiliary_loss_can_be_added_or_removed_without_changing_primary():
    logits = torch.tensor([[0.0, 0.0]], requires_grad=True)
    auxiliary = torch.tensor(3.0, requires_grad=True)
    output = {"logits": logits}
    batch = {"label_index": torch.tensor([0])}

    baseline = compose_training_loss(output, batch)
    assert baseline.total is baseline.primary
    assert baseline.auxiliary == {}

    term = AuxiliaryLoss("example_loss", 0.25, lambda _output, _batch, _weights: auxiliary)
    composed = compose_training_loss(output, batch, (term,))
    assert composed.primary.item() == pytest.approx(baseline.primary.item())
    assert composed.total.item() == pytest.approx(baseline.primary.item() + 0.75)
    assert composed.auxiliary == {"example_loss": auxiliary}
    composed.total.backward()
    assert logits.grad is not None
    assert auxiliary.grad.item() == pytest.approx(0.25)


def test_disabled_auxiliary_is_not_evaluated_and_keeps_zero_metric():
    logits = torch.tensor([[0.0, 0.0]], requires_grad=True)

    def unexpected(_output, _batch, _weights):
        pytest.fail("disabled auxiliary loss must not read its inputs")

    composed = compose_training_loss(
        {"logits": logits},
        {"label_index": torch.tensor([0])},
        (AuxiliaryLoss("unused_loss", 0.0, unexpected),),
    )
    assert composed.total is composed.primary
    assert composed.auxiliary["unused_loss"].item() == 0.0


def test_auxiliary_metric_names_must_be_unique():
    output = {"logits": torch.zeros((1, 2))}
    batch = {"label_index": torch.tensor([0])}
    terms = (
        AuxiliaryLoss("duplicate", 0.0, lambda _output, _batch, _weights: torch.tensor(0.0)),
        AuxiliaryLoss("duplicate", 0.0, lambda _output, _batch, _weights: torch.tensor(0.0)),
    )
    with pytest.raises(ValueError, match="duplicate auxiliary loss metric"):
        compose_training_loss(output, batch, terms)


def test_quality_loss_gates_ce_and_value_preference_together():
    logits = torch.tensor([[0.0, 0.0], [0.0, 0.0]], requires_grad=True)
    batch = {
        "label_index": torch.tensor([0, 0]),
        "quality_label_levels": torch.tensor([[3], [0]]),
        "quality_label_mask": torch.tensor([[True], [False]]),
        "quality_annotation_available": torch.tensor([True, False]),
        "source_quality": torch.tensor([0.0, -1.0]),
        "action_values": torch.tensor([[2.0, 1.0], [2.0, 1.0]]),
        "action_legal_mask": torch.ones(2, 2, dtype=torch.bool),
    }
    terms = configured_auxiliary_losses(
        value_preference=ValuePreferenceConfig(enabled=True, loss_weight=0.05)
    )
    loss = compose_training_loss(
        {"logits": logits}, batch, terms,
        action_quality=ActionQualityLossConfig(enabled=True),
    )
    assert loss.primary.item() == pytest.approx(torch.log(torch.tensor(2.0)).item() / 2)
    assert loss.auxiliary["value_preference_loss"].item() > 0
    loss.total.backward()
    assert torch.equal(logits.grad[0], torch.zeros(2))
    assert not torch.equal(logits.grad[1], torch.zeros(2))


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
        configured_auxiliary_losses(
            value_preference=ValuePreferenceConfig(enabled=True, loss_weight=0.5),
        ),
    )
    assert losses.auxiliary["value_preference_loss"].item() > 0.0
    assert losses.total.item() > losses.primary.item()


def test_disabled_value_loss_leaves_primary_loss_unchanged():
    output = {
        "logits": torch.zeros((1, 2), requires_grad=True),
    }
    losses = compose_training_loss(
        output,
        {
            "label_index": torch.tensor([0]),
            "action_values": torch.tensor([[2.0, 1.0]]),
            "action_legal_mask": torch.ones((1, 2), dtype=torch.bool),
        },
        configured_auxiliary_losses(value_preference=ValuePreferenceConfig(enabled=False)),
    )
    assert losses.total is losses.primary
    assert losses.total.item() == pytest.approx(torch.log(torch.tensor(2.0)).item())
    assert losses.auxiliary["value_preference_loss"].item() == 0.0
