"""低精度 ONNX 图的输入值与权重精度测试。"""

from __future__ import annotations

import math

import pytest
from ccg_config.onnx import read_onnx
from ccg_fixtures.onnx_export import _write_small_checkpoint, _write_small_profile
from ccg_kernels.pytorch.backend import torch
from ccg_models_export.runtime.precision import (
    parity_max_abs_tolerance,
    precision_onnx_data_type,
)


@pytest.mark.parametrize("precision", ("float16", "bf16"))
def test_low_precision_export_keeps_fp32_input_values_and_weights(tmp_path, precision):
    """真实导出检查匿名转置权重仍为 FP32，主干及输出维持原部署精度。"""
    assert parity_max_abs_tolerance(precision) == (5e-3 if precision == "float16" else 2.5e-1)
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    from ccg_models_export.export.checkpoint import load_policy_contracts
    from ccg_models_export.export.graph import export_and_stamp
    from onnx import numpy_helper

    checkpoint = tmp_path / "checkpoint.pt"
    _write_small_checkpoint(checkpoint)
    profile = tmp_path / "profile.json"
    _write_small_profile(profile)
    contracts = load_policy_contracts(
        checkpoint_path=checkpoint, deployment_profile_path=profile, precision=precision,
    )
    package = tmp_path / "graph"
    package.mkdir()
    artifacts = export_and_stamp(onnx=onnx, contracts=contracts, package_dir=package, opset=18, precision=precision)
    model_proto = read_onnx(artifacts.model_path, onnx.load)
    float_inputs = {"scene_vectors", "history_skill_features", "history_state_vectors", "current_state_vectors"}
    assert all(value.type.tensor_type.elem_type == onnx.TensorProto.FLOAT for value in model_proto.graph.input if value.name in float_inputs)
    assert model_proto.graph.output[0].type.tensor_type.elem_type == precision_onnx_data_type(precision, onnx.TensorProto)
    expected = contracts.policy.model.input_encoder.skill_feat_proj.weight.detach().T.cpu()
    assert any(
        initializer.data_type == onnx.TensorProto.FLOAT
        and tuple(initializer.dims) == tuple(expected.shape)
        and torch.equal(torch.from_numpy(numpy_helper.to_array(initializer).copy()), expected)
        for initializer in model_proto.graph.initializer
    )
    assert artifacts.alignment["onnx_float_initializer_dtype_counts"]["float32"] > 1
    assert artifacts.alignment["onnx_requested_precision_initializer_count"] > 1
    assert artifacts.alignment["onnx_other_float_initializer_max_elements"] <= 1
    expected_dead = contracts.policy.model.input_encoder.dead_embed.weight.detach().cpu()
    assert any(
        initializer.data_type == onnx.TensorProto.FLOAT
        and len(initializer.dims) >= 3
        and initializer.dims[-1] == expected_dead.shape[-1]
        and torch.equal(torch.from_numpy(numpy_helper.to_array(initializer).copy()).reshape(-1, expected_dead.shape[-1]),
                        expected_dead.expand(math.prod(initializer.dims[:-1]), -1))
        for initializer in model_proto.graph.initializer
    )
