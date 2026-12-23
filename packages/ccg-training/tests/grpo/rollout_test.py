"""GRPO 采样的 CPU 决策副本可参与反向传播。"""

from __future__ import annotations

from ccg_kernels.pytorch.backend import torch
from ccg_training.grpo.rollout import _detach_batch_to_cpu


def test_rollout_decision_copy_leaves_inference_mode():
    with torch.inference_mode():
        source = {"values": torch.ones((1, 2))}
        copied = _detach_batch_to_cpu(source)

    assert copied["values"].is_inference() is False
