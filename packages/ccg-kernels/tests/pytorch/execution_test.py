"""张量搬运与自动混合精度的设备约束。"""

from contextlib import contextmanager, nullcontext
from unittest.mock import Mock

import pytest
import torch
from ccg_kernels.pytorch.execution import (
    autocast_context,
    inference_precision,
    move_batch,
    preferred_torch_device,
)


@pytest.mark.parametrize(("available", "current_index", "expected"), [
    (False, 2, "cpu"),
    (True, RuntimeError("CUDA initialization failed"), "cpu"),
    (True, 2, "cuda:2"),
])
def test_preferred_torch_device_fixes_device_at_initialization(monkeypatch, available, current_index, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    current_device = Mock(return_value=current_index, side_effect=current_index if isinstance(current_index, RuntimeError) else None)
    monkeypatch.setattr(torch.cuda, "current_device", current_device)

    assert preferred_torch_device() == torch.device(expected)
    assert current_device.call_count == int(available)


@pytest.mark.parametrize(("native_bf16", "expected"), [(True, "bf16"), (False, "float32")])
def test_inference_precision_checks_native_bf16_on_the_selected_cuda_device(monkeypatch, native_bf16, expected):
    select_device = Mock(return_value=nullcontext())
    supports_bf16 = Mock(return_value=native_bf16)
    monkeypatch.setattr(torch.cuda, "device", select_device)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", supports_bf16)
    device = torch.device("cuda:2")

    assert inference_precision(device, "bf16") == expected
    select_device.assert_called_once_with(device)
    supports_bf16.assert_called_once_with(including_emulation=False)


def test_move_batch_preserves_metadata():
    batch = {"tensor": torch.ones(1), "metadata": "keep"}
    moved = move_batch(batch, torch.device("cpu"))
    assert moved["metadata"] == "keep"
    assert torch.equal(moved["tensor"], batch["tensor"])


def test_float32_autocast_disables_and_restores_surrounding_cpu_autocast():
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with autocast_context(torch.device("cpu"), "float32"):
            assert not torch.is_autocast_enabled("cpu")
        assert torch.is_autocast_enabled("cpu")


@pytest.mark.parametrize("precision", ["bf16", "float16"])
def test_low_precision_autocast_requires_cuda(precision):
    with pytest.raises(ValueError, match="requires a CUDA device"):
        autocast_context(torch.device("cpu"), precision)


@pytest.mark.parametrize(("precision", "dtype"), [("bf16", torch.bfloat16), ("float32", torch.float32)])
@pytest.mark.parametrize(("device_name", "current_index", "switch_device"), [
    ("cuda", 0, False),
    ("cuda:2", 2, False),
    ("cuda:2", 0, True),
])
def test_cuda_autocast_follows_selected_device(monkeypatch, device_name, current_index, switch_device, precision, dtype):
    called = {}
    current_device = Mock(return_value=current_index)
    active_device = torch.device("cuda", current_index)

    @contextmanager
    def selected_device(device):
        nonlocal active_device
        previous = active_device
        active_device = device
        try:
            yield
        finally:
            active_device = previous

    select_device = Mock(side_effect=selected_device)

    def fake_autocast(*, device_type, dtype, enabled):
        called.update(device_type=device_type, dtype=dtype, enabled=enabled)
        assert select_device.call_count == int(switch_device)
        return nullcontext()

    monkeypatch.setattr(torch, "autocast", fake_autocast)
    monkeypatch.setattr(torch.cuda, "current_device", current_device)
    monkeypatch.setattr(torch.cuda, "device", select_device)
    device = torch.device(device_name)
    with autocast_context(device, precision):
        assert active_device.index == (device.index if switch_device else current_index)
    assert active_device.index == current_index
    assert called == {"device_type": "cuda", "dtype": dtype, "enabled": dtype != torch.float32}
    assert current_device.call_count == int(device.index is not None)
    if switch_device:
        select_device.assert_called_once_with(device)
