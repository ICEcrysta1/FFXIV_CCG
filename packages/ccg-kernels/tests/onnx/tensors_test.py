"""ONNX Runtime Tensor I/O 测试。"""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
from ccg_kernels.onnx.tensors import (
    run_ort_tensors,
)
from ccg_kernels.pytorch.backend import torch


def test_cpu_tensor_runtime_uses_numpy_only_for_bool(monkeypatch):
    class FakeOrtValue:
        dlpack_inputs: ClassVar[list[torch.Tensor]] = []
        numpy_inputs: ClassVar[list[tuple[np.ndarray, str, int]]] = []

        @classmethod
        def from_dlpack(cls, value):
            cls.dlpack_inputs.append(value)
            return value

        @classmethod
        def ortvalue_from_numpy(cls, value, *, device_type, device_id):
            cls.numpy_inputs.append((value, device_type, device_id))
            return torch.from_numpy(value.copy())

    class FakeBinding:
        def __init__(self):
            self.inputs = {}
            self.outputs = []

        def bind_ortvalue_input(self, name, value):
            self.inputs[name] = value

        def bind_output(self, _name, _device_type, _device_id):
            return None

        def get_outputs(self):
            return self.outputs

    class FakeSession:
        def __init__(self):
            self.binding = FakeBinding()

        @staticmethod
        def get_providers():
            return ("CPUExecutionProvider",)

        def io_binding(self):
            return self.binding

        def run_with_iobinding(self, binding):
            binding.outputs = [binding.inputs["values"]]

    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(OrtValue=FakeOrtValue),
    )
    values = torch.tensor([[1.0, -2.0]], dtype=torch.float32)
    mask = torch.tensor([[True, False]])

    outputs = run_ort_tensors(
        FakeSession(),
        {"values": values, "mask": mask},
        ("output",),
    )

    assert torch.equal(outputs[0], values)
    assert len(FakeOrtValue.dlpack_inputs) == 1
    dlpack_value = FakeOrtValue.dlpack_inputs[0]
    assert torch.equal(dlpack_value, values)
    assert dlpack_value.dtype == torch.float32
    assert dlpack_value.device.type == "cpu"
    assert len(FakeOrtValue.numpy_inputs) == 1
    bool_array, device_type, device_id = FakeOrtValue.numpy_inputs[0]
    assert bool_array.dtype == np.bool_
    assert device_type == "cpu"
    assert device_id == 0
