"""主损失数值与梯度回归。"""

import pytest
import torch
import torch.nn.functional as F
from ccg_kernels.losses.primary import primary_loss


def test_primary_loss_owns_cross_entropy_calculation():
    logits = torch.tensor([[2.0, 0.0], [0.0, 1.0]], requires_grad=True)
    batch = {"label_index": torch.tensor([0, 1])}
    output = {"logits": logits}

    loss = primary_loss(output, batch)
    expected = F.cross_entropy(logits, batch["label_index"])
    assert loss.item() == pytest.approx(expected.item())
    loss.backward()
    assert logits.grad is not None


def test_primary_loss_promotes_bf16_logits_to_float32():
    logits = torch.tensor([[2.0, 0.0]], dtype=torch.bfloat16, requires_grad=True)
    batch = {"label_index": torch.tensor([0])}

    loss = primary_loss({"logits": logits}, batch)
    assert loss.dtype is torch.float32
    expected = F.cross_entropy(logits.float(), batch["label_index"])
    assert loss.item() == pytest.approx(expected.item())
    loss.backward()
    assert logits.grad is not None
