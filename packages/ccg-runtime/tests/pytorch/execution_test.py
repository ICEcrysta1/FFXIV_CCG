"""张量搬运与自动混合精度的设备约束。"""

from contextlib import nullcontext

import pytest
import torch
from ccg_runtime.pytorch.execution import autocast_context, move_batch


def test_move_batch_preserves_metadata():
    batch = {"tensor": torch.ones(1), "metadata": "keep"}
    moved = move_batch(batch, torch.device("cpu"))
    assert moved["metadata"] == "keep"
    assert torch.equal(moved["tensor"], batch["tensor"])


def test_float32_autocast_allows_cpu():
    with autocast_context(torch.device("cpu"), "float32"):
        pass


@pytest.mark.parametrize("precision", ["bf16", "float16"])
def test_low_precision_autocast_requires_cuda(precision):
    with pytest.raises(ValueError, match="requires a CUDA device"):
        autocast_context(torch.device("cpu"), precision)


def test_bf16_autocast_uses_cuda(monkeypatch):
    called = {}

    def fake_autocast(**kwargs):
        called.update(kwargs)
        return nullcontext()

    monkeypatch.setattr(torch, "autocast", fake_autocast)
    with autocast_context(torch.device("cuda"), "bf16"):
        pass
    assert called == {"device_type": "cuda", "dtype": torch.bfloat16}
