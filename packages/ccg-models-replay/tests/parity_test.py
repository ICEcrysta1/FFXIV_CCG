"""PyTorch 与 ORT 双跑验收报告测试。"""

from __future__ import annotations

import json
from dataclasses import replace
from threading import get_ident
from types import SimpleNamespace

import pytest
from ccg_config.repetition import RepetitionConfig
from ccg_config.replay import AutoregressiveReplayConfig
from ccg_contracts.action_space import ActionSpace
from ccg_contracts.data_spec import DataSpec
from ccg_contracts.skill_vocab import SkillVocab
from ccg_kernels.pytorch.backend import torch
from ccg_models_replay import parity as parity_module


@pytest.mark.parametrize(
    ("precision", "compute_precision", "reference_mode"),
    (("float32", "float32", None), ("float16", "float16", "fp16_output"),
     ("bf16", "bf16", None), ("bf16", "float32", "bf16_float_compute")),
)
def test_parity_failure_writes_auditable_partial_report(
    monkeypatch, tmp_path, precision, compute_precision, reference_mode,
):
    class FakeBackend:
        def __init__(self, name, logits):
            self.name = name
            self.logits = logits
            self.source_path = tmp_path / f"{name}.model"
            self.model_config = SimpleNamespace(context_capacity=1024, history_reset_keep=8)
            self.input_device = torch.device("cpu")
            self.data_spec = DataSpec(
                "black_mage", 3, 7, 1, 1, 1, 1, ("fire_iii", "fire_iv", "blizzard_iii"),
                ("kind",), (1, 2, 3), (True, True, True),
            )
            self.input_contract = SimpleNamespace(
                to_dict=lambda: {"version": 1}, create_normalizer=lambda: object(),
                create_skill_vocab=lambda: SkillVocab.from_entries(self.vocab_entries),
            )
            self.repetition = RepetitionConfig()
            self.vocab_entries = ((100, 1), (200, 2), (300, 3))
            self.execution_provider = name
            self.contract = SimpleNamespace(precision=precision)
            self.compute_precision = compute_precision
            self.reference_modes = []

        def enable_fp16_output_quantization(self):
            self.reference_modes.append("fp16_output")

        def enable_bf16_float_compute(self):
            self.reference_modes.append("bf16_float_compute")

        def raw_logits(self, _batch, _action_keys):
            return self.logits

        def configure_cache(self, _enabled):
            return None

        @staticmethod
        def metrics():
            return SimpleNamespace(to_dict=lambda: {"calls": 1})

    reference = FakeBackend("pytorch", torch.tensor([[1.0, 2.0, 3.0]]))
    compared = FakeBackend("onnxruntime", torch.tensor([[4.0, 2.0, 1.0]]))
    compared._fixed_inputs = lambda batch, keys, **_kwargs: {}
    compared._run_fixed = lambda _inputs: compared.logits
    compared.package_dir = tmp_path / "deployment"
    compared.manifest = SimpleNamespace(payload={"runtime_targets": {}})

    class FakeReplay:
        def __init__(self, _config, *, session):
            self.backend = session.backend
            self.data_spec = reference.data_spec

        def run(self):
            self.backend.raw_logits(
                {"action_legal_mask": torch.tensor([[True, True, True]])},
                ("fire_iii", "fire_iv", "blizzard_iii"),
            )
            raise AssertionError("unreachable")

    monkeypatch.setattr(parity_module, "OrtPolicyBackend", lambda *_args, **_kwargs: compared)
    monkeypatch.setattr(parity_module, "PyTorchPolicyBackend", lambda *_args, **_kwargs: reference)
    prepared_actions = []
    monkeypatch.setattr(
        parity_module.ReplayCacheStore, "prepare",
        lambda *_args, **kwargs: prepared_actions.append(kwargs["expected_action_space"]),
    )

    closed = []
    class FakeSession:
        def __init__(self, _config, **kwargs):
            self.backend = kwargs["backend"]

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            closed.append(self)

    monkeypatch.setattr(parity_module, "AutoregressiveReplaySession", FakeSession)
    monkeypatch.setattr(parity_module, "AutoregressiveReplay", FakeReplay)
    monkeypatch.setattr(
        parity_module,
        "parity_artifact_bindings",
        lambda **_kwargs: {
            "manifest": {"filename": "manifest.json", "sha256": "a" * 64},
            "model": {"filename": "model.onnx", "sha256": "b" * 64},
            "checkpoint": {"filename": "checkpoint.pt", "sha256": "c" * 64},
            "deployment_contract_sha256": "d" * 64,
        },
    )
    monkeypatch.setattr(
        parity_module,
        "package_runtime_targets",
        lambda **_kwargs: {},
    )
    monkeypatch.setattr(
        parity_module,
        "record_parity_result",
        lambda **_kwargs: pytest.fail("ad-hoc parity must not mutate release state"),
    )
    config = AutoregressiveReplayConfig(
        checkpoint_path=tmp_path / "checkpoint.pt",
        output_path=tmp_path / "rollout.md",
        scene_json_path=tmp_path / "scene.json",
        cache_dir=tmp_path / "cache",
        model_context_capacity=33,
        cache_shard_size=4,
        cache_max_shards=2,
        max_history=8,
        device="cpu",
        job_tag="black_mage",
        use_kv_cache=False,
    )
    output = tmp_path / "parity.json"

    with pytest.raises(AssertionError, match="audit report written"):
        parity_module.run_rollout_parities(
            [config],
            onnx_package_path=tmp_path / "deployment",
            provider="CPUExecutionProvider",
            output_paths=[output],
        )

    report = json.loads(output.read_text(encoding="utf-8"))
    expected_modes = [] if reference_mode is None else [reference_mode]
    assert reference.reference_modes == expected_modes
    assert prepared_actions == [ActionSpace.from_data_spec(reference.data_spec)]
    assert report["status"] == "failed"
    assert report["release_gate"] == {"enabled": False, "version": 1}
    assert report["error"]["type"] == "AssertionError"
    assert report["parity"]["passed"] is False
    assert report["parity"]["first_divergence"]["decision_index"] == 0
    assert report["parity"]["decisions"][0]["max_diff_action"] == "fire_iii"
    assert report["rollout"]["action_sequence_match"] is False

    for options, message in [
        ({"tolerance": 1.0}, "fixed by manifest precision"),
        ({"configs": [replace(config, policy_precision="float16" if precision != "float16" else "float32")]},
         "differs from the existing deployment package"),
    ]:
        with pytest.raises(ValueError, match=message):
            parity_module.run_rollout_parities(
                options.get("configs", [config]), tolerance=options.get("tolerance"),
                onnx_package_path=tmp_path / "deployment", provider="CPUExecutionProvider",
                output_paths=[output], release_gate=True,
            )

    recorded = []
    monkeypatch.setattr(
        parity_module,
        "record_parity_result",
        lambda **kwargs: recorded.append(kwargs),
    )
    formal_output = tmp_path / "formal-parity.json"
    with pytest.raises(AssertionError, match="audit report written"):
        parity_module.run_rollout_parities(
            [config],
            onnx_package_path=tmp_path / "deployment",
            provider="CPUExecutionProvider",
            output_paths=[formal_output],
            release_gate=True,
        )
    assert recorded == [
        {
            "package_dir": compared.package_dir,
            "parity_report_path": formal_output.resolve(),
        }
    ]
    formal_report = json.loads(formal_output.read_text(encoding="utf-8"))
    assert formal_report["release_gate"] == {"enabled": True, "version": 1}

    class EmptyFailReplay(FakeReplay):
        def run(self):
            raise RuntimeError("scene compilation failed before first decision")

    monkeypatch.setattr(parity_module, "AutoregressiveReplay", EmptyFailReplay)
    empty_output = tmp_path / "empty-parity.json"
    with pytest.raises(AssertionError, match="audit report written"):
        parity_module.run_rollout_parities(
            [config],
            onnx_package_path=tmp_path / "deployment",
            provider="CPUExecutionProvider",
            output_paths=[empty_output],
        )

    empty_report = json.loads(empty_output.read_text(encoding="utf-8"))
    assert empty_report["status"] == "failed"
    assert empty_report["parity"]["passed"] is False
    assert empty_report["parity"]["decision_count"] == 0
    assert empty_report["rollout"]["action_sequence_match"] is False
    assert len(closed) == 3
    assert reference.reference_modes == expected_modes * 3


@pytest.mark.parametrize(
    "tolerance",
    (float("nan"), float("inf"), -float("inf"), -1.0),
)
def test_parity_rejects_non_finite_or_negative_tolerance(
    monkeypatch,
    tmp_path,
    tolerance,
):
    compared = SimpleNamespace(contract=SimpleNamespace(precision="float32"))
    monkeypatch.setattr(
        parity_module,
        "OrtPolicyBackend",
        lambda *_args, **_kwargs: compared,
    )
    config = AutoregressiveReplayConfig(
        checkpoint_path=tmp_path / "checkpoint.pt",
        output_path=tmp_path / "rollout.md",
        scene_json_path=tmp_path / "scene.json",
        cache_dir=tmp_path / "cache",
        model_context_capacity=33,
        cache_shard_size=4,
        cache_max_shards=2,
    )

    with pytest.raises(ValueError, match="finite and >= 0"):
        parity_module.run_rollout_parities(
            [config],
            onnx_package_path=tmp_path / "deployment",
            provider="CPUExecutionProvider",
            output_paths=[tmp_path / "parity.json"],
            tolerance=tolerance,
        )


def test_parallel_parity_isolates_reports_and_registers_all_results_on_owner(policy_config, monkeypatch, tmp_path, engines):
    reference, config = policy_config
    candidate = type(reference)()
    candidate.name = "fixed-candidate"
    candidate.contract = SimpleNamespace(precision="float32")
    candidate.package_dir = tmp_path / "deployment"
    candidate.manifest = SimpleNamespace(payload={})
    active_counts = []
    original_logits = candidate.raw_logits
    def infer(batch, keys):
        active_counts.append(engines[0].active_count)
        # 只有真实场景验收失败，空场景仍必须完成并单独登记成功结果。
        return original_logits(batch, keys) + (0.1 if batch["scene_mask"].any() else 0)
    candidate._fixed_inputs = lambda batch, keys, **_kwargs: {
        name: value for name, value in batch.items() if isinstance(value, torch.Tensor)
    }
    candidate._run_fixed = lambda inputs: infer(inputs, candidate.data_spec.action_keys)
    monkeypatch.setattr(parity_module, "PyTorchPolicyBackend", lambda *_a, **_k: reference)
    monkeypatch.setattr(parity_module, "OrtPolicyBackend", lambda *_a, **_k: candidate)
    monkeypatch.setattr(parity_module, "parity_artifact_bindings", lambda **_k: {})
    monkeypatch.setattr(parity_module, "package_runtime_targets", lambda **_k: {})
    owner = get_ident()
    registered = []
    def register(**kwargs):
        assert get_ident() == owner
        registered.append(kwargs["parity_report_path"])
    monkeypatch.setattr(parity_module, "record_parity_result", register)
    paths = [tmp_path / "empty.json", tmp_path / "scene.json"]
    with pytest.raises(AssertionError, match="audit report written"):
        parity_module.run_rollout_parities(
            [replace(config, scene_mode="empty"), config], output_paths=paths,
            onnx_package_path=candidate.package_dir, provider="CPUExecutionProvider",
            release_gate=True, workers=2,
        )
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    assert [report["status"] for report in reports] == ["passed", "failed"]
    assert registered == paths
    assert len(engines) == 1 and engines[0]._engine is None
    assert max(active_counts) == 2
    for report in reports:
        rows = report["parity"]["decisions"]
        assert len(rows) > 1
        assert [row["decision_index"] for row in rows] == list(range(len(rows)))
