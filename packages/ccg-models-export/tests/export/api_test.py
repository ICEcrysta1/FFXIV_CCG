"""ONNX 包导出、后端一致性与发布验收测试。"""

from __future__ import annotations

import json
import os
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from ccg_models_export.config.config import OnnxExportConfig
from ccg_models_export.contracts.contract import (
    TENSOR_INPUT_NAMES,
    make_inputs,
    slice_dynamic_inputs,
)
from ccg_models_export.contracts.deployment_contract import (
    DEPLOYMENT_CONTRACT_VERSION,
    DEPLOYMENT_MANIFEST_VERSION,
    DeploymentContract,
    DeploymentManifest,
)
from ccg_models_export.contracts.deployment_profile import DeploymentProfile
from ccg_models_export.export.api import export_package
from ccg_models_export.export.checkpoint import load_policy
from ccg_models_export.release import release as release_module
from ccg_models_export.release.policy import minimum_empty_action_budget
from ccg_models_export.release.release import (
    parity_artifact_bindings,
    record_parity_result,
    record_successful_parity,
    verify_release,
)
from ccg_models_export.runtime.ort_runtime import create_ort_session
from ccg_models_export.runtime.precision import (
    parity_max_abs_tolerance,
    precision_tolerances,
)
from ccg_models_export.runtime.tensor_runtime import (
    GOLDEN_BF16_ENCODING,
    run_ort_tensors,
)
from ccg_models_replay.backends import (
    OrtPolicyBackend,
    ParityPolicyBackend,
    PyTorchPolicyBackend,
)

from common.policy.data.contracts.input_contract import TOKEN_ENCODING_CONTRACT
from tests._onnx_export_fixtures import (
    CHECKPOINT_PATH,
    _load_current_checkpoint,
    _write_small_checkpoint,
    _write_small_profile,
)


def test_failed_export_keeps_previous_valid_directory(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    output = tmp_path / "deployment"
    output.mkdir()
    sentinel = output / "manifest.json"
    sentinel.write_text("previous", encoding="utf-8")

    def fail(**_kwargs):
        raise RuntimeError("validation failed")

    monkeypatch.setattr("ccg_models_export.export.api.validate_export_environment", fail)
    with pytest.raises(RuntimeError, match="validation failed"):
        export_package(OnnxExportConfig(
            checkpoint_path=checkpoint,
            output_dir=output,
            deployment_profile_path=None,
            opset=18,
            precision="float32",
            ort_provider="CPUExecutionProvider",
            validation_devices=("cpu",),
            overwrite=True,
        ))

    assert sentinel.read_text(encoding="utf-8") == "previous"
    assert not list(tmp_path.glob(".deployment.export-*"))


@pytest.mark.parametrize("activation", ("gelu", "swiglu"))
def test_small_model_exports_checker_and_ort_validated_package(tmp_path, activation):
    onnx = pytest.importorskip("onnx")
    jsonschema = pytest.importorskip("jsonschema")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    checkpoint = tmp_path / "checkpoint.pt"
    data_spec, _input_contract = _write_small_checkpoint(
        checkpoint,
        activation=activation,
        qk_norm_scale=1.7,
        logit_softcap=7.5,
    )
    profile = tmp_path / "deployment-profile.json"
    _write_small_profile(profile)
    output = tmp_path / "deployment"

    export_package(OnnxExportConfig(
        checkpoint_path=checkpoint,
        output_dir=output,
        deployment_profile_path=profile,
        opset=18,
        precision="float32",
        ort_provider="CPUExecutionProvider",
        validation_devices=("cpu",),
        overwrite=False,
    ))

    assert {
        "export_report.json",
        "capacity_report.json",
        "golden_inputs.npz",
        "golden_outputs.npz",
        "manifest.json",
        "manifest.schema.json",
        "model.onnx",
        "torch_export_report.md",
    } <= {path.name for path in output.iterdir()}
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == DEPLOYMENT_MANIFEST_VERSION
    assert manifest["contract"]["contract_version"] == DEPLOYMENT_CONTRACT_VERSION
    assert manifest["contract"]["model_input_contract"] == json.loads(json.dumps(_input_contract.to_dict()))
    assert manifest["contract"]["capacity"]["padding_direction"] == "right"
    assert manifest["contract"]["capacity"]["context_capacity"] == 12
    assert manifest["contract"]["capacity"]["capacity_unit"] == "tokens"
    assert manifest["contract"]["capacity"]["history_tokens_per_action"] == 2
    assert manifest["contract"]["capacity"]["total_token_count"] == 12
    assert manifest["contract"]["capacity"]["token_order"] == TOKEN_ENCODING_CONTRACT["token_order"]
    assert manifest["contract"]["capacity"]["effective_sequence_length"] == "scene_valid + 2 * history_valid + dead_valid + 1"
    assert "dead_valid=1" in manifest["golden"]["case"]
    provenance = manifest["contract"]["capacity_provenance"]
    assert provenance["context_capacity_source"] == "checkpoint.model_config.context_capacity"
    assert manifest["contract"]["model_config"]["d_model"] == 16
    assert manifest["contract"]["model_config"]["transformer_activation"] == activation
    assert manifest["contract"]["model_config"]["qk_norm_scale"] == 1.7
    assert manifest["contract"]["model_config"]["logit_softcap"] == 7.5
    assert manifest["contract"]["model_input_contract"]["token_encoding"]["output_projection"] == (
        TOKEN_ENCODING_CONTRACT["output_projection"]
    )
    assert manifest["contract"]["model_input_contract"]["token_encoding"]["logit_softcap"] == (
        TOKEN_ENCODING_CONTRACT["logit_softcap"]
    )
    residual = manifest["contract"]["residual_composition"]
    assert residual["type"] == "hyper_connections"
    assert (residual["hc_mult"], residual["hc_sinkhorn_iters"], residual["hc_eps"]) == (4, 20, 1e-6)
    assert residual["pre_handoff"] == "next_sublayer"
    assert manifest["contract"]["model_config"]["swiglu_limit"] == 10.0
    assert manifest["model"]["external_data"] is False
    # 导出常量折叠可能合并初始化值，因此仍以保留绝大多数模型权重作为验收。
    assert manifest["model"]["retained_float_initializer_ratio"] >= 0.98
    assert manifest["model"]["onnx_other_float_initializer_max_elements"] <= 1
    exported_model = onnx.load(output / "model.onnx")
    assert any(node.op_type == "Tanh" for node in exported_model.graph.node)
    assert not any(node.op_type == "LayerNormalization" for node in exported_model.graph.node)
    assert not any(".norm" in tensor.name for tensor in exported_model.graph.initializer)
    assert [
        item["name"] for item in manifest["contract"]["tensor_outputs"]
    ] == ["raw_logits"]
    loaded = DeploymentManifest.load(output / "manifest.json")
    assert loaded.contract.data_spec == data_spec

    # 结构与固定格式统一由 JSON Schema 拒绝，编码和部署精度仍需跨字段校验。
    invalid_manifests = (
        {key: value for key, value in manifest.items() if key != "format"},
        {**manifest, "unexpected": True},
        {**manifest, "format": "unsupported"},
        {**manifest, "golden": {**manifest["golden"], "format": "unsupported"}},
    )
    invalid_path = output / "invalid-schema-manifest.json"
    for invalid in invalid_manifests:
        invalid_path.write_text(json.dumps(invalid), encoding="utf-8")
        with pytest.raises(jsonschema.ValidationError):
            DeploymentManifest.load(invalid_path, verify_files=False)
    wrong_encoding = deepcopy(manifest)
    wrong_encoding["golden"]["float_encoding"] = GOLDEN_BF16_ENCODING
    invalid_path.write_text(json.dumps(wrong_encoding), encoding="utf-8")
    with pytest.raises(ValueError, match="golden encoding differs from contract precision"):
        DeploymentManifest.load(invalid_path, verify_files=False)

    # 机制、初始化元数据及版本均由 checkpoint 权威配置决定。
    for missing_field in ("hc_mult", "hc_sinkhorn_iters", "hc_eps"):
        incomplete = deepcopy(manifest["contract"])
        incomplete["model_config"].pop(missing_field)
        with pytest.raises(ValueError, match="missing hyper-connection fields"):
            DeploymentContract.from_dict(incomplete)
    for field in ("pre_handoff", "initial_pre_mix", "residual_mix", "compute_dtype"):
        forged = deepcopy(manifest["contract"])
        forged["residual_composition"][field] = "legacy"
        with pytest.raises(ValueError, match="authoritative layouts"):
            DeploymentContract.from_dict(forged)

    # 同宽旧普通残差部署图也必须拒绝。
    previous_layernorm_contract = deepcopy(manifest["contract"])
    previous_layernorm_contract["contract_version"] = DEPLOYMENT_CONTRACT_VERSION - 1
    with pytest.raises(ValueError, match="unsupported deployment contract version"):
        DeploymentContract.from_dict(previous_layernorm_contract)

    fixed_inputs = make_inputs(
        data_spec,
        loaded.contract.capacity,
        state_layout=loaded.contract.input_contract.schema.state_layout(data_spec.action_keys),
        vocab_size=8,
        scene_valid=2,
        history_valid=3,
        dead_valid=3,
        dtype=torch.float32,
        seed=73,
    )
    dynamic_inputs = slice_dynamic_inputs(
        fixed_inputs,
        scene_valid=2,
        history_valid=3,
        dead_valid=3,
    )
    live_batch = dict(zip(TENSOR_INPUT_NAMES, dynamic_inputs, strict=True))
    live_batch.update(
        {
            "action_legal_mask": torch.tensor([[True, False, True]]),
            "action_keys": [list(data_spec.action_keys)],
            "history_action_keys": [["fire_iii", "fire_iv", "fire_iv"]],
        }
    )
    pytorch_backend = PyTorchPolicyBackend(
        checkpoint,
        device="cpu",
        use_kv_cache=False,
    )
    ort_backend = OrtPolicyBackend(output, provider="CPUExecutionProvider")
    comparison = ParityPolicyBackend(pytorch_backend, ort_backend)
    comparison.raw_logits(live_batch, data_spec.action_keys)
    parity = comparison.rows[-1]
    assert parity["passed"]
    assert parity["max_abs_diff"] <= 1e-4
    assert parity["top1_match"] is True
    assert parity["top3_set_match"] is True
    assert parity["reference_top3"] == parity["compared_top3"]

    # 同一个 ORT 图必须消费死亡 mask；去掉事件后仍与 PyTorch 一致，且输出确实变化。
    without_dead = {**live_batch, "history_dead_mask": torch.zeros_like(live_batch["history_dead_mask"])}
    dead_logits = ort_backend.raw_logits(live_batch, data_spec.action_keys)
    no_dead_logits = ort_backend.raw_logits(without_dead, data_spec.action_keys)
    assert (dead_logits - no_dead_logits).abs().max().item() > 1e-4
    comparison.raw_logits(without_dead, data_spec.action_keys)
    assert comparison.rows[-1]["passed"]

    # 已学习的四路混合影响真实 logits；导出 parity 不能仅覆盖默认初始化。
    mix = pytorch_backend.model.encoder.residual_mix
    saved_mix = deepcopy(mix.state_dict())
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        learned_logits = pytorch_backend.model(live_batch)["logits"]
        for module in mix:
            module.reset_parameters()
        initialized_logits = pytorch_backend.model(live_batch)["logits"]
        mix.load_state_dict(saved_mix)
    assert (learned_logits - initialized_logits).abs().max().item() > 1e-4

    tampered = deepcopy(manifest)
    tampered["contract"]["data_spec"]["action_keys"][0:2] = reversed(
        tampered["contract"]["data_spec"]["action_keys"][0:2]
    )
    tampered_path = output / "tampered-manifest.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch|differ"):
        DeploymentManifest.load(tampered_path, verify_files=False)
    for previous_manifest_version in (1, 11):
        legacy = deepcopy(manifest)
        legacy["manifest_version"] = previous_manifest_version
        legacy_path = output / "legacy-manifest.json"
        legacy_path.write_text(json.dumps(legacy), encoding="utf-8")
        with pytest.raises(ValueError, match="re-export"):
            DeploymentManifest.load(legacy_path, verify_files=False)
    malformed = deepcopy(manifest)
    malformed["manifest_version"] = {"unexpected": 2}
    malformed_path = output / "malformed-manifest.json"
    malformed_path.write_text(json.dumps(malformed), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest_version must be an integer"):
        DeploymentManifest.load(malformed_path, verify_files=False)
    export_report_path = output / "export_report.json"
    export_report_before = export_report_path.read_bytes()
    report = json.loads(export_report_path.read_text(encoding="utf-8"))
    assert report["status"] == "graph_validated"
    assert report["release_gate"] == "requires_rollout_parity"
    assert report["onnx_checker"] == "passed"
    assert report["shape_inference"] == "passed"
    assert report["ort_session"] == "passed"
    assert report["ort_cpu_fallback_disabled"] is False

    bindings = parity_artifact_bindings(
        manifest=loaded,
        manifest_path=output / "manifest.json",
        checkpoint_path=checkpoint,
    )

    def write_parity(
        name,
        *,
        scene_mode,
        decision_count,
        output_gcds,
        status="passed",
    ):
        path = tmp_path / name
        path.write_text(
            json.dumps(
                {
                    "status": status,
                    "precision": "float32",
                    "tolerance": parity_max_abs_tolerance("float32"),
                    "release_gate": {
                        "enabled": True,
                        "version": 1,
                    },
                    "scene_mode": scene_mode,
                    "request": {
                        "max_steps": (
                            100
                            if scene_mode == "cache"
                            else minimum_empty_action_budget(128)
                        ),
                        "max_gcds": 128 if scene_mode == "empty" else None,
                    },
                    "artifacts": bindings,
                    "runtime_targets": report["runtime_targets"],
                    "rollout": {
                        "output_gcds": output_gcds,
                        "action_sequence_match": True,
                    },
                    "parity": {
                        "decision_count": decision_count,
                        "max_abs_diff": 0.0,
                    },
                }
            ),
            encoding="utf-8",
        )
        return path

    failed_path = write_parity(
        "failed-empty.json",
        scene_mode="empty",
        decision_count=140,
        output_gcds=128,
        status="failed",
    )
    failed_payload = json.loads(failed_path.read_text(encoding="utf-8"))
    failed_payload["artifacts"]["model"]["sha256"] = "0" * 64
    failed_path.write_text(json.dumps(failed_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="artifact bindings differ"):
        record_parity_result(
            package_dir=output,
            parity_report_path=failed_path,
        )
    failed_payload["artifacts"] = bindings
    failed_path.write_text(json.dumps(failed_payload), encoding="utf-8")
    ad_hoc_payload = deepcopy(failed_payload)
    ad_hoc_payload["release_gate"]["enabled"] = False
    ad_hoc_path = tmp_path / "ad-hoc-empty.json"
    ad_hoc_path.write_text(json.dumps(ad_hoc_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="formal release gate"):
        record_parity_result(
            package_dir=output,
            parity_report_path=ad_hoc_path,
        )
    loose_payload = deepcopy(failed_payload)
    loose_payload["tolerance"] = 1.0
    loose_path = tmp_path / "loose-empty.json"
    loose_path.write_text(json.dumps(loose_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest precision policy"):
        record_parity_result(
            package_dir=output,
            parity_report_path=loose_path,
        )
    scene_first_path = record_successful_parity(
        package_dir=output,
        parity_report_path=write_parity(
            "scene-first.json",
            scene_mode="cache",
            decision_count=100,
            output_gcds=80,
        ),
    )
    scene_first = json.loads(scene_first_path.read_text(encoding="utf-8"))
    assert scene_first["status"] == "parity_in_progress"
    assert scene_first["requirements"] == {
        "empty_scene_128_gcd": False,
        "scene_100_decisions": True,
    }
    failed_release_path = record_parity_result(
        package_dir=output,
        parity_report_path=failed_path,
    )
    failed_release = json.loads(
        failed_release_path.read_text(encoding="utf-8")
    )
    assert failed_release["status"] == "parity_failed"
    assert failed_release["release_report_version"] == 3
    assert failed_release["release_gate_version"] == 1
    assert failed_release["parity_reports"][0]["precision"] == "float32"
    assert failed_release["parity_reports"][0]["tolerance"] == pytest.approx(1e-5)

    release_path = record_successful_parity(
        package_dir=output,
        parity_report_path=write_parity(
            "empty.json",
            scene_mode="empty",
            decision_count=140,
            output_gcds=128,
        ),
    )
    released = json.loads(release_path.read_text(encoding="utf-8"))
    assert released["status"] == "release_validated"
    assert released["requirements"] == {
        "empty_scene_128_gcd": True,
        "scene_100_decisions": True,
    }
    assert all(
        evidence["sha256"] in evidence["filename"]
        for evidence in released["parity_reports"]
    )
    assert any(
        evidence["status"] == "failed"
        for evidence in released["superseded_parity_reports"]
    )
    verify_release(output)
    assert export_report_path.read_bytes() == export_report_before
    assert report["status"] == "graph_validated"
    assert report["release_gate"] == "requires_rollout_parity"
    release_before = (output / "release_report.json").read_bytes()
    v2_release = deepcopy(released)
    v2_release["release_report_version"] = 2
    (output / "release_report.json").write_text(
        json.dumps(v2_release),
        encoding="utf-8",
    )
    verified_v2 = verify_release(output, audit_history=True)
    assert verified_v2["release_report_version"] == 2
    assert verified_v2["status"] == "release_validated"
    assert verified_v2["superseded_parity_reports"] == released[
        "superseded_parity_reports"
    ]
    assert export_report_path.read_bytes() == export_report_before

    v2_failed_release = deepcopy(failed_release)
    v2_failed_release["release_report_version"] = 2
    v2_failed_superseded = next(
        evidence
        for evidence in released["parity_reports"]
        if evidence["scenario"] == "empty_128_gcd"
    )
    v2_failed_release["superseded_parity_reports"] = [
        v2_failed_superseded
    ]
    (output / "release_report.json").write_text(
        json.dumps(v2_failed_release),
        encoding="utf-8",
    )
    verified_failed_v2 = verify_release(
        output,
        require_validated=False,
        audit_history=True,
    )
    assert verified_failed_v2["release_report_version"] == 2
    assert verified_failed_v2["status"] == "parity_failed"
    assert verified_failed_v2["superseded_parity_reports"] == [
        v2_failed_superseded
    ]
    with pytest.raises(ValueError, match="has not passed"):
        verify_release(output)
    (output / "release_report.json").write_bytes(release_before)

    superseded = released["superseded_parity_reports"][0]
    superseded_path = output / superseded["filename"]
    superseded_before = superseded_path.read_bytes()
    superseded_path.write_bytes(b"tampered superseded evidence")
    runtime_release = verify_release(output)
    assert "superseded_parity_reports" not in runtime_release
    with pytest.raises(ValueError, match="superseded parity evidence hash mismatch"):
        verify_release(output, audit_history=True)
    superseded_path.write_bytes(superseded_before)

    active_evidence_before = {
        evidence["filename"]: (output / evidence["filename"]).read_bytes()
        for evidence in released["parity_reports"]
    }
    evidence_filenames_before = {
        path.name for path in output.glob("parity_*.json")
    }
    original_atomic_write = release_module.write_json_atomic

    def interrupt_release_commit(path, payload):
        if Path(path).name == "release_report.json":
            raise OSError("simulated release commit interruption")
        original_atomic_write(path, payload)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(release_module, "write_json_atomic", interrupt_release_commit)
        with pytest.raises(OSError, match="simulated release commit interruption"):
            record_successful_parity(
                package_dir=output,
                parity_report_path=write_parity(
                    "interrupted-empty.json",
                    scene_mode="empty",
                    decision_count=141,
                    output_gcds=128,
                ),
            )
        with pytest.raises(OSError, match="simulated release commit interruption"):
            record_successful_parity(
                package_dir=output,
                parity_report_path=write_parity(
                    "interrupted-existing-empty.json",
                    scene_mode="empty",
                    decision_count=140,
                    output_gcds=128,
                ),
            )
    assert (output / "release_report.json").read_bytes() == release_before
    assert {
        filename: (output / filename).read_bytes()
        for filename in active_evidence_before
    } == active_evidence_before
    assert {
        path.name for path in output.glob("parity_*.json")
    } == evidence_filenames_before
    verify_release(output)

    active_scene = next(
        evidence
        for evidence in released["parity_reports"]
        if evidence["scenario"] == "scene_100_decisions"
    )
    scene_path = output / active_scene["filename"]
    scene_before = scene_path.read_bytes()
    record_parity_result(
        package_dir=output,
        parity_report_path=write_parity(
            "failed-scene-after-release.json",
            scene_mode="cache",
            decision_count=100,
            output_gcds=80,
            status="failed",
        ),
    )
    assert (output / "release_report.json").read_bytes() == release_before
    assert scene_path.read_bytes() == scene_before
    legacy_release = json.loads(release_before)
    legacy_release["release_report_version"] = 1
    legacy_release.pop("release_gate_version")
    (output / "release_report.json").write_text(
        json.dumps(legacy_release),
        encoding="utf-8",
    )
    audited_legacy = verify_release(output, require_validated=False)
    assert audited_legacy["legacy_status"] == "release_validated"
    assert audited_legacy["status"] == "parity_in_progress"
    assert audited_legacy["requirements"] == {
        "empty_scene_128_gcd": False,
        "scene_100_decisions": False,
    }
    assert audited_legacy["parity_reports"] == []
    assert {
        evidence["filename"] for evidence in audited_legacy["legacy_parity_reports"]
    } >= {
        evidence["filename"] for evidence in legacy_release["parity_reports"]
    }
    with pytest.raises(ValueError, match="legacy deployment release evidence"):
        verify_release(output)

    valid_legacy_release = deepcopy(legacy_release)
    legacy_release["parity_reports"][0]["filename"] = "missing-parity.json"
    (output / "release_report.json").write_text(
        json.dumps(legacy_release),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="legacy deployment release evidence"):
        verify_release(output)
    with pytest.raises(ValueError, match="evidence hash mismatch"):
        verify_release(output, require_validated=False)
    (output / "release_report.json").write_text(
        json.dumps(valid_legacy_release),
        encoding="utf-8",
    )
    migrated_path = record_successful_parity(
        package_dir=output,
        parity_report_path=write_parity(
            "migrated-empty.json",
            scene_mode="empty",
            decision_count=140,
            output_gcds=128,
        ),
    )
    migrated = json.loads(migrated_path.read_text(encoding="utf-8"))
    assert migrated["release_report_version"] == 3
    assert migrated["status"] == "parity_in_progress"
    assert len(migrated["parity_reports"]) == 1
    assert {
        evidence["filename"] for evidence in migrated["superseded_parity_reports"]
    } >= {
        evidence["filename"]
        for evidence in valid_legacy_release["parity_reports"]
        if evidence["scenario"] != "empty_128_gcd"
    }
    verify_release(output, require_validated=False)
    (output / "release_report.json").write_bytes(release_before)

    tampered_release = json.loads(release_before)
    tampered_release["parity_reports"][0]["tolerance"] = 1.0
    (output / "release_report.json").write_text(
        json.dumps(tampered_release),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="requirements differ"):
        verify_release(output)
    (output / "release_report.json").write_bytes(release_before)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("activation", ("gelu", "swiglu"))
@pytest.mark.parametrize("logit_softcap", (torch.finfo(torch.float16).tiny, 7.5, torch.finfo(torch.float16).max))
def test_small_float16_model_exports_and_runs_on_strict_cuda(tmp_path, activation, logit_softcap):
    """FP32 softcap 后返回 FP16，真实图、manifest 与严格 CUDA ORT 必须一致。"""
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        pytest.skip("ORT CUDAExecutionProvider is unavailable")

    checkpoint = tmp_path / "checkpoint.pt"
    data_spec, input_contract = _write_small_checkpoint(
        checkpoint, activation=activation, logit_softcap=logit_softcap,
    )
    profile = tmp_path / "deployment-profile.json"
    _write_small_profile(profile)
    output = export_package(OnnxExportConfig(
        checkpoint_path=checkpoint,
        output_dir=tmp_path / "deployment",
        deployment_profile_path=profile,
        opset=18,
        precision="float16",
        ort_provider="CUDAExecutionProvider",
        validation_devices=("cuda",),
        overwrite=False,
    ))

    loaded = DeploymentManifest.load(output / "manifest.json", verify_files=True)
    manifest = loaded.payload
    assert manifest["contract"]["precision"] == "float16"
    assert manifest["contract"]["model_input_contract"] == json.loads(json.dumps(input_contract.to_dict()))
    assert manifest["contract"]["model_config"]["logit_softcap"] == logit_softcap
    assert manifest["contract"]["tensor_outputs"][0]["dtype"] == "tensor(float16)"
    assert all(field["dtype"] == "tensor(float)" for field in manifest["contract"]["tensor_inputs"] if "vectors" in field["name"] or field["name"] == "history_skill_features")
    assert manifest["model"]["compute_precision"] == "float16"

    exported_model = onnx.load(output / "model.onnx")
    assert exported_model.graph.output[0].name == "raw_logits"
    assert exported_model.graph.output[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT16
    # cap 仍在 FP32 运算；输出的最终舍入不能把 Tanh 本身降成 FP16。
    inferred = onnx.shape_inference.infer_shapes(exported_model)
    value_types = {
        value.name: value.type.tensor_type.elem_type
        for value in (*inferred.graph.input, *inferred.graph.value_info, *inferred.graph.output)
    }
    tanh_nodes = [node for node in inferred.graph.node if node.op_type == "Tanh"]
    assert tanh_nodes
    for node in tanh_nodes:
        assert value_types[node.input[0]] == value_types[node.output[0]] == onnx.TensorProto.FLOAT

    report = json.loads((output / "export_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "graph_validated"
    assert report["ort_provider"] == "CUDAExecutionProvider"
    assert report["ort_cpu_fallback_disabled"] is True
    assert report["ort_padding_matrix"]
    assert all(row["argmax_match"] for row in report["ort_padding_matrix"])
    assert max(row["max_logit_abs_diff"] for row in report["ort_padding_matrix"]) <= parity_max_abs_tolerance("float16")

    session, _, active = create_ort_session(ort, output / "model.onnx", "CUDAExecutionProvider")
    assert active[0] == "CUDAExecutionProvider"
    assert session.get_outputs()[0].type == "tensor(float16)"
    policy, _, vocab_size, dtype, saved = load_policy(checkpoint, precision="float16")
    assert dtype == torch.float16
    torch.testing.assert_close(
        policy.model.output_head.weight,
        saved["model_state_dict"]["output_head.weight"].half(),
        rtol=0,
        atol=0,
    )
    for name, tensor in policy.model.input_encoder.state_dict().items():
        assert tensor.dtype == torch.float32
        torch.testing.assert_close(tensor, saved["model_state_dict"][f"input_encoder.{name}"], rtol=0, atol=0)
    inputs = make_inputs(
        data_spec, loaded.contract.capacity,
        state_layout=loaded.contract.input_contract.schema.state_layout(data_spec.action_keys),
        vocab_size=vocab_size, scene_valid=2, history_valid=3,
        dtype=dtype, seed=73,
    )
    policy.to(device="cuda")
    with torch.no_grad():
        expected = policy(*(tensor.cuda() for tensor in inputs))
    actual = run_ort_tensors(session, dict(zip(TENSOR_INPUT_NAMES, inputs, strict=True)))[0]
    assert actual.dtype == expected.dtype == torch.float16
    assert torch.isfinite(actual).all()
    rtol, atol = precision_tolerances(torch.float16)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    assert torch.equal(actual.argmax(dim=-1), expected.argmax(dim=-1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("activation", ("gelu", "swiglu"))
def test_small_bf16_model_exports_and_runs_on_strict_cuda(tmp_path, activation):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    onnxscript = pytest.importorskip("onnxscript")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        pytest.skip("ORT CUDAExecutionProvider is unavailable")
    if not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA device does not support BF16")

    checkpoint = tmp_path / "checkpoint.pt"
    _, input_contract = _write_small_checkpoint(checkpoint, activation=activation)
    profile = tmp_path / "deployment-profile.json"
    _write_small_profile(profile)
    output = export_package(OnnxExportConfig(
        checkpoint_path=checkpoint,
        output_dir=tmp_path / "deployment",
        deployment_profile_path=profile,
        opset=18,
        precision="bf16",
        ort_provider="CUDAExecutionProvider",
        validation_devices=("cuda",),
        overwrite=False,
    ))

    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == DEPLOYMENT_MANIFEST_VERSION
    assert manifest["contract"]["contract_version"] == DEPLOYMENT_CONTRACT_VERSION
    assert manifest["contract"]["model_input_contract"] == json.loads(json.dumps(input_contract.to_dict()))
    assert manifest["contract"]["precision"] == "bf16"
    assert manifest["contract"]["model_config"]["logit_softcap"] == 15.0
    assert manifest["contract"]["residual_composition"]["type"] == "hyper_connections"
    assert manifest["model"]["compute_precision"] == "float32"
    assert manifest["exporter"]["onnxscript"] == onnxscript.__version__
    assert manifest["contract"]["tensor_outputs"][0]["dtype"] == (
        "tensor(bfloat16)"
    )
    assert manifest["golden"]["float_encoding"] == GOLDEN_BF16_ENCODING
    assert manifest["model"]["onnx_other_float_initializer_max_elements"] <= 1
    assert manifest["model"]["onnx_float_initializer_dtype_counts"]["bfloat16"] > 0
    assert manifest["model"]["onnx_float_initializer_dtype_counts"]["float32"] > 1
    assert all(field["dtype"] == "tensor(float)" for field in manifest["contract"]["tensor_inputs"] if "vectors" in field["name"] or field["name"] == "history_skill_features")
    exported_model = onnx.load(output / "model.onnx")
    assert any(node.op_type == "Tanh" for node in exported_model.graph.node)
    assert not any(node.op_type == "LayerNormalization" for node in exported_model.graph.node)
    assert not any(".norm" in tensor.name for tensor in exported_model.graph.initializer)
    model_metadata = {item.key: item.value for item in exported_model.metadata_props}
    assert model_metadata["ffxiv.precision"] == "bf16"
    assert model_metadata["ffxiv.compute_precision"] == "float32"
    assert model_metadata["ffxiv.history_tokens_per_action"] == "2"
    assert model_metadata["ffxiv.total_token_count"] == "12"
    assert model_metadata["ffxiv.context_capacity"] == "12"
    assert model_metadata["ffxiv.capacity_unit"] == "tokens"
    assert "ffxiv.history_capacity" not in model_metadata
    assert "ffxiv.scene_capacity" not in model_metadata
    report = json.loads((output / "export_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "graph_validated"
    assert report["release_gate"] == "requires_rollout_parity"
    assert report["ort_provider"] == "CUDAExecutionProvider"
    assert report["ort_cpu_fallback_disabled"] is True
    assert report["runtime_targets"] == {
        "execution_provider": "CUDAExecutionProvider",
        "python": {
            "package": "onnxruntime-gpu",
            "version": ort.__version__,
        },
        "dotnet": {
            "package": "Microsoft.ML.OnnxRuntime.Gpu",
            "version": ort.__version__,
        },
    }
    assert max(
        row["max_logit_abs_diff"] for row in report["ort_padding_matrix"]
    ) <= parity_max_abs_tolerance("bf16")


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

    output = export_package(OnnxExportConfig(
        checkpoint_path=CHECKPOINT_PATH,
        output_dir=tmp_path / "deployment",
        deployment_profile_path=profile_path,
        opset=18,
        precision="bf16",
        ort_provider="CUDAExecutionProvider",
        validation_devices=("cuda",),
        overwrite=False,
    ))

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
