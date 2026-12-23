from __future__ import annotations

import pytest
from ccg_kernels.pytorch.backend import torch
from ccg_training.metrics import MetricAccumulator


def test_metric_accumulator_reads_once_and_does_not_retain_graph(monkeypatch):
    totals = MetricAccumulator(("loss", "accuracy"), device="cpu")
    calls = []
    original_cpu = torch.Tensor.cpu

    def record_cpu(value, *args, **kwargs):
        calls.append(value.shape)
        return original_cpu(value, *args, **kwargs)

    def reject_item(*_args, **_kwargs):
        pytest.fail("metric accumulation must not call item")

    monkeypatch.setattr(torch.Tensor, "cpu", record_cpu)
    monkeypatch.setattr(torch.Tensor, "item", reject_item)
    totals.update({"loss": torch.tensor(2.0, requires_grad=True), "accuracy": torch.tensor(0.5)}, weight=3)
    totals.update({"loss": torch.tensor(4.0, requires_grad=True), "accuracy": torch.tensor(1.0)}, weight=1)
    assert not calls
    assert totals.totals.grad_fn is None
    assert not totals.totals.requires_grad
    assert totals.mean() == {"loss": 2.5, "accuracy": 0.625}
    assert calls == [torch.Size([2])]
    assert MetricAccumulator(("loss",), device="cpu").mean() == {"loss": 0.0}
