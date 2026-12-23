"""真实 checkpoint 的完整导出与 ONNX Runtime 验收。"""

from __future__ import annotations

import json
import os

import pytest
import torch
from ccg_models_export import DeploymentManifest
from ccg_models_export.contracts.deployment_profile import DeploymentProfile
from ccg_models_export.export import export_package
from tests._onnx_export_fixtures import CHECKPOINT_PATH, _load_current_checkpoint


@pytest.mark.skipif(not CHECKPOINT_PATH.is_file(), reason="real checkpoint artifact is absent")
@pytest.mark.skipif(
    os.environ.get("RUN_REAL_ONNX_EXPORT") != "1",
    reason="set RUN_REAL_ONNX_EXPORT=1 for the slow full export gate",
)
def test_real_checkpoint_full_export_profile_and_ort(tmp_path):
    """显式慢速门禁：真实 profile、契约、导出、checker 和 ORT 必须全链路通过。"""
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    providers = ort.get_available_providers()
    if "CUDAExecutionProvider" not in providers:
        pytest.skip("ORT CUDAExecutionProvider is unavailable")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("native CUDA BF16 is unavailable")
    checkpoint = _load_current_checkpoint()
    profile_path = DeploymentProfile.default_path(
        str(checkpoint["data_spec"]["job_tag"])
    )
    profile = DeploymentProfile.load(profile_path)
    required_positions = int(checkpoint["model_config"]["context_capacity"])
    embedding = checkpoint["model_state_dict"]["input_encoder.skill_embed.weight"]

    output = export_package(
        checkpoint_path=CHECKPOINT_PATH,
        output_dir=tmp_path / "deployment",
        deployment_profile_path=profile_path,
        opset=18,
        precision="bf16",
        ort_provider="CUDAExecutionProvider",
        validation_devices=("cuda",),
        overwrite=False,
    )

    assert (output / "model.onnx").is_file()
    assert (output / "manifest.json").is_file()
    assert int(embedding.shape[0]) == len(profile.vocab_entries) + 1 == 26

    manifest = DeploymentManifest.load(output / "manifest.json", verify_files=True)
    contract = manifest.contract
    assert manifest.payload["opset"] == 18
    assert contract.precision == "bf16"
    assert contract.data_spec.job_tag == "black_mage"
    assert contract.capacity.context_capacity == required_positions
    assert contract.data_spec.num_actions == len(contract.data_spec.action_keys)
    assert contract.vocab_entries == profile.vocab_entries
    assert contract.capacity.total_token_count == required_positions

    report = json.loads(
        (output / "export_report.json").read_text(encoding="utf-8")
    )
    assert report["status"] == "graph_validated"
    assert report["onnx_checker"] == "passed"
    assert report["shape_inference"] == "passed"
    assert report["ort_session"] == "passed"
    assert report["ort_provider"] == "CUDAExecutionProvider"
    assert report["precision"] == "bf16"
