"""动作质量降权和设备同步边界。"""

from __future__ import annotations

import pytest
import torch
from ccg_config.action_quality import (
    ActionQualityLossConfig,
)
from ccg_kernels.losses.action_quality import action_quality_sample_weights
from torch.utils._python_dispatch import TorchDispatchMode


def test_quality_weights_only_discount_tagged_actions_and_take_strongest_error():
    batch = {
        "label_index": torch.zeros(4, dtype=torch.long),
        "quality_label_levels": torch.tensor([[1, 2], [3, 0], [0, 0], [3, 0]]),
        "quality_label_mask": torch.tensor([[True, True], [True, False], [False, False], [True, False]]),
        "quality_annotation_available": torch.tensor([True, True, False, True]),
        "source_quality": torch.tensor([0.0, 0.0, -1.0, 0.9777]),
    }
    config = ActionQualityLossConfig(enabled=True)
    weights = action_quality_sample_weights(batch, config)
    expected_top = 1.0 - torch.exp(-torch.tensor((0.9777 / 0.6) ** 4))
    assert weights.tolist() == pytest.approx([0.5, 0.0, 1.0, expected_top.item()])


def test_quality_multiple_labels_take_maximum_configured_weight():
    batch = {
        "label_index": torch.tensor([0]),
        "quality_label_levels": torch.tensor([[1, 3]]),
        "quality_label_mask": torch.tensor([[True, True]]),
        "quality_annotation_available": torch.tensor([True]),
        "source_quality": torch.tensor([0.0]),
    }
    config = ActionQualityLossConfig(
        enabled=True, severity_weights=(0.8, 0.5, 0.3)
    )
    assert action_quality_sample_weights(batch, config).item() == pytest.approx(0.2)


def test_quality_empty_labels_preserve_regular_bc_weight():
    batch = {
        "label_index": torch.tensor([0, 1]),
        "quality_label_levels": torch.empty(2, 0, dtype=torch.int32),
        "quality_label_mask": torch.empty(2, 0, dtype=torch.bool),
        "quality_annotation_available": torch.tensor([False, True]),
        "source_quality": torch.tensor([-1.0, 0.5]),
    }
    assert action_quality_sample_weights(
        batch, ActionQualityLossConfig(enabled=True)
    ).tolist() == [1.0, 1.0]


@pytest.mark.parametrize("unknown_quality", [-1.0, float("nan"), float("inf"), -float("inf")])
def test_quality_weights_ignore_unknown_percentile_for_untagged_target(unknown_quality):
    batch = {
        "label_index": torch.tensor([0, 0]),
        "quality_label_levels": torch.tensor([[3], [0]]),
        "quality_label_mask": torch.tensor([[True], [False]]),
        "quality_annotation_available": torch.tensor([True, False]),
        "source_quality": torch.tensor([0.5, unknown_quality]),
    }
    weights = action_quality_sample_weights(batch, ActionQualityLossConfig(enabled=True))
    expected = -torch.expm1(-torch.tensor((0.5 / 0.6) ** 4))
    assert weights.tolist() == pytest.approx([expected.item(), 1.0])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("layout", ["empty", "untagged", "mixed"])
def test_quality_weights_do_not_read_device_scalars(device, dtype, layout):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    levels = torch.tensor([[1, 2], [3, 0], [0, 0]], device=device)
    mask = torch.tensor([[True, True], [True, False], [False, False]], device=device)
    if layout == "empty":
        levels, mask = levels[:, :0], mask[:, :0]
    elif layout == "untagged":
        mask.zero_()
    batch = {
        "label_index": torch.zeros(3, dtype=torch.long, device=device),
        "quality_label_levels": levels,
        "quality_label_mask": mask,
        "quality_annotation_available": torch.tensor([True, True, False], device=device),
        "source_quality": torch.tensor([0.0, 0.0, float("nan")], dtype=dtype, device=device),
    }

    class RejectScalarReads(TorchDispatchMode):
        """阻止 bool/item 等设备标量读取，覆盖 CPU 与 CUDA 的同一计算路径。"""

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten._local_scalar_dense.default:
                pytest.fail("quality weighting must not read tensor scalars on the host")
            return func(*args, **(kwargs or {}))

    with RejectScalarReads():
        weights = action_quality_sample_weights(batch, ActionQualityLossConfig(enabled=True))
    assert weights.dtype == torch.float32
    expected = [0.5, 0.0, 1.0] if layout == "mixed" else [1.0, 1.0, 1.0]
    assert weights.tolist() == pytest.approx(expected)
