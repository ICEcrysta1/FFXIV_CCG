"""回放后端的精度、输入、性能计数与输出一致性测试。"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from ccg_models_replay import backends
from ccg_models_replay import replay as replay_module
from ccg_models_replay.backends import (
    ParityPolicyBackend,
    PyTorchPolicyBackend,
    compare_backend_logits,
)
from ccg_models_replay.replay import AutoregressiveReplaySession

from common.policy.config import ModelConfig
from common.policy.data import DataSpec, SkillVocab
from common.policy.data.encoding.context_encoding import ContextEncoder
from common.policy.model import CausalPolicyModel, RepetitionConfig
from common.policy.model import repetition as repetition_module
from common.pytorch.runtime import model_dtype
from tests.training._causal_fixtures import make_data_spec
from tests.training._common_fixtures import make_dataset, make_demo_pt
from training import TrainingCollator


def test_replay_device_rejects_unavailable_cuda(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        backends._resolve_torch_device("cuda")


@pytest.mark.parametrize("metadata,precision,expected_dtype", [
    ({"training_parameter_precision": "float32"}, None, torch.float32),
    ({"training_parameter_precision": "float32"}, "bf16", torch.bfloat16),
    ({}, None, torch.bfloat16),
])
def test_backend_restores_parameter_precision_without_changing_bf16_compute(
    tmp_path, monkeypatch, metadata, precision, expected_dtype,
):
    """真实 CPU 前向覆盖训练精度恢复；仅将后端的 CUDA 设备要求替换为 CPU 执行。"""
    from ccg_models_export.contracts.contract import (
        TENSOR_INPUT_NAMES,
        CapacityContract,
        make_inputs,
    )

    from tests._onnx_export_fixtures import _write_small_checkpoint

    checkpoint = tmp_path / "model.pt"
    spec, _ = _write_small_checkpoint(checkpoint)
    saved = torch.load(checkpoint, weights_only=True)
    saved.update(training_precision="bf16", **metadata)
    torch.save(saved, checkpoint)
    original_to = backends.CausalPolicyModel.to
    monkeypatch.setattr(backends, "_resolve_torch_device", lambda _name: torch.device("cuda"))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(backends.PyTorchPolicyBackend, "_synchronize", lambda _self: None)

    def to_cpu(model, *, device):
        assert device.type == "cuda"
        return original_to(model, device="cpu")

    monkeypatch.setattr(backends.CausalPolicyModel, "to", to_cpu)
    contexts = []

    def cpu_autocast(device, compute_precision):
        contexts.append((device.type, compute_precision))
        return torch.autocast(device_type="cpu", dtype=model_dtype(compute_precision))

    monkeypatch.setattr(backends, "autocast_context", cpu_autocast)
    backend = backends.PyTorchPolicyBackend(
        checkpoint, device="cuda", use_kv_cache=False, precision=precision,
    )
    assert backend.precision == "bf16"
    for name, parameter in backend.model.named_parameters():
        parameter_dtype = torch.float32 if name.startswith(('input_encoder.', 'encoder.residual_mix.')) else expected_dtype
        assert parameter.dtype == parameter_dtype, name
        torch.testing.assert_close(parameter, saved["model_state_dict"][name].to(parameter_dtype), rtol=0, atol=0)
    assert any(
        not torch.equal(value, value.bfloat16().float())
        for value in saved["model_state_dict"].values() if value.is_floating_point()
    )
    inputs = make_inputs(
        spec, CapacityContract(context_capacity=12), vocab_size=8, scene_valid=1, history_valid=1,
        state_layout=backend.input_contract.schema.state_layout(spec.action_keys),
        dtype=torch.float32, seed=7,
    )
    batch = dict(zip(TENSOR_INPUT_NAMES, inputs, strict=True))
    logits = backend.raw_logits(batch, spec.action_keys)
    assert contexts == [("cuda", "bf16")]
    assert logits.dtype == torch.float32 and torch.isfinite(logits).all()


@pytest.mark.parametrize(("parameter_precision", "precision"), [
    (None, None),
    ("float64", None),
    ("float64", "float32"),
])
def test_backend_rejects_invalid_saved_parameter_precision_even_with_explicit_override(
    tmp_path, parameter_precision, precision,
):
    """显式部署精度也不能掩盖 checkpoint 中损坏的参数精度元数据。"""
    from tests._onnx_export_fixtures import _write_small_checkpoint

    checkpoint = tmp_path / "model.pt"
    _write_small_checkpoint(checkpoint)
    saved = torch.load(checkpoint, weights_only=True)
    saved["training_parameter_precision"] = parameter_precision
    torch.save(saved, checkpoint)
    with pytest.raises(ValueError, match="training_parameter_precision"):
        PyTorchPolicyBackend(checkpoint, device="cpu", use_kv_cache=False, precision=precision)


@pytest.mark.parametrize("drift", ["reorder_disabled", "add_disabled", "remove_disabled"])
@pytest.mark.parametrize("use_kv_cache", [False, True])
def test_checkpoint_restores_history_embedding_and_logits_after_yaml_vocab_drift(tmp_path, monkeypatch, drift, use_kv_cache):
    """真实模型、回放会话和 batcher 使用训练时词表，当前 YAML 改变不影响行身份。"""
    from dataclasses import asdict

    from ccg_models_replay.context import LiveBatchBuilder

    from common.context.output import CANONICAL_CONTEXT_SCHEMA_VERSION
    from common.game.config import load_project_config
    from common.policy.data import ActionSpace, ModelInputContract, Normalizer
    from common.policy.data.contracts import skill_vocab as vocab_module
    from common.policy.data.schema import (
        TRAINING_SAMPLE_SCHEMA_VERSION,
        SceneWindowSchema,
        StateFeatureGroup,
        TrainingSchema,
    )

    project = load_project_config(job_tag="black_mage")
    disabled = replace(project.job.skills[0], key="zzzz_disabled", game_id=900001, enabled=False)
    original = replace(project, job=replace(project.job, skills=(*project.job.skills, disabled)))
    vocab = SkillVocab.build_from_config(original)
    actions = ActionSpace.from_config(original, skill_vocab=vocab)
    keys = ("previous_action_after.time_seconds", "previous_action_after.mp",
            "request_state.time_seconds", "request_state.mp")
    keys += tuple(f"{prefix}.{field}" for prefix in ("previous_action_after", "request_state")
                  for field in ("next_untargetable_in_seconds", "downtime_remaining_seconds"))
    skill_state_keys = tuple(f"{prefix}.{key}.{field}" for prefix in ("previous_action_after", "request_state")
                            for key in actions.action_keys
                            for field in ("available", "current_charges", "next_cooldown_seconds"))
    schema = TrainingSchema(
        serialization_format="test", sample_schema_version=TRAINING_SAMPLE_SCHEMA_VERSION,
        context_schema_version=CANONICAL_CONTEXT_SCHEMA_VERSION, scene_context_mode="absolute",
        scene_windows=(SceneWindowSchema.from_feature_keys(
            context_key="targetable_window_context", scene_type_id=0,
            feature_keys=("start_offset_seconds", "end_offset_seconds", "duration_seconds"),
        ),), state_groups=(
            StateFeatureGroup("player_state", "player_state_feature_keys", keys, "anchored_delta"),
            StateFeatureGroup("skill_state", "skill_state_feature_keys", skill_state_keys, "absolute_numeric"),
        ), state_snapshots=("previous_action_after", "request_state"),
        skill_history_fields=("kind", "potency"),
    )
    layout = schema.state_layout(actions.action_keys)
    spec = DataSpec(job_tag="black_mage", num_actions=len(actions.action_keys),
                    state_dim=layout.state_dim, base_state_dim=layout.base_state_dim,
                    scene_dim=3, skill_feature_dim=2, num_scene_types=1,
                    action_keys=actions.action_keys, skill_feature_names=("kind", "potency"),
                    action_to_vocab_id=actions.action_to_vocab_id, action_is_gcd=actions.action_is_gcd)
    normalizer = Normalizer()
    normalizer.ensure_job_resources("black_mage")
    contract = ModelInputContract.from_training(data_spec=spec, schema=schema, normalizer=normalizer, skill_vocab=vocab)
    config = ModelConfig(d_model=8, n_layers=1, n_heads=2, num_kv_heads=1, ff_dim=16,
                         dropout=0.0, context_capacity=10, history_reset_keep=4)
    with torch.random.fork_rng():
        torch.manual_seed(20261004)
        model = CausalPolicyModel(spec, config, vocab_size=vocab.size()).eval()
    path = tmp_path / "model.pt"
    torch.save({"data_spec": asdict(spec), "model_config": asdict(config),
                "input_contract": contract.to_dict(), "model_state_dict": model.state_dict()}, path)
    canonical = {
        "schema_version": CANONICAL_CONTEXT_SCHEMA_VERSION,
        "history_cursor": 3,
        "action_keys": actions.action_keys, "action_legal_mask": [True] * len(actions.action_keys),
        "skill_history_context": [
            {"skill_id": 3577, "skill_key": "fire_iv", "kind": 1, "potency": 310},
            {"skill_id": 900001, "skill_key": "zzzz_disabled", "kind": 1, "potency": 0},
            {"skill_id": 0, "skill_key": "ogcd_wait", "kind": 0, "potency": 0},
        ],
        "state_history_context": {"player_state_feature_keys": keys, "tokens": [
            {"player_state": [0.0, 10000.0, 1.0, 8000.0]},
            {"player_state": [2.0, 8000.0, 3.0, 6000.0]},
            {"player_state": [3.0, 6000.0, 4.0, 6000.0]},
        ]},
        "current_state_context": {"player_state_feature_keys": keys, "tokens": [
            {"player_state": [4.0, 6000.0, 5.0, 6200.0]},
        ]},
    }

    for name in ("state_history_context", "current_state_context"):
        canonical[name]["skill_state_feature_keys"] = skill_state_keys
        for token in canonical[name]["tokens"]:
            token["player_state"].extend([0.0] * 4)
            token["skill_state"] = [1, 1, 0] * (2 * spec.num_actions)

    def build(saved_vocab, saved_normalizer):
        return LiveBatchBuilder(
            backend=None, vocab=saved_vocab, normalizer=saved_normalizer, schema=schema,
            skill_feature_names=spec.skill_feature_names, device=torch.device("cpu"), max_history=4,
            model_config=config,
            action_keys=spec.action_keys, action_is_gcd=spec.action_is_gcd,
            scene_provider=SimpleNamespace(at_time=lambda _: (torch.tensor([[0.0, 1.0, 1.0]]), torch.zeros(1, dtype=torch.long)),
                                           state_at=lambda _: SimpleNamespace(next_downtime_eta=0.0, downtime_remaining=0.0)),
        ).build_from_canonical(canonical, gcd_phase=True, max_history=4)[0]

    before = build(vocab, contract.create_normalizer())
    reference = PyTorchPolicyBackend(path, device="cpu", use_kv_cache=use_kv_cache)
    expected = reference.raw_logits(before, spec.action_keys)
    if drift == "reorder_disabled":
        modified_skills = (*project.job.skills, replace(disabled, key="aaa_disabled"))
    elif drift == "add_disabled":
        modified_skills = (*original.job.skills, replace(disabled, key="aaa_new_disabled", game_id=900002))
    else:
        modified_skills = project.job.skills
    changed = replace(project, job=replace(project.job, skills=modified_skills))
    assert dict(SkillVocab.build_from_config(changed)) != dict(vocab)
    monkeypatch.setattr(vocab_module, "load_project_config", lambda *_a, **_kw: changed)
    monkeypatch.setattr(replay_module, "load_project_config", lambda *_a, **_kw: changed)
    backend = PyTorchPolicyBackend(path, device="cpu", use_kv_cache=use_kv_cache)
    replay_config = SimpleNamespace(job_tag="black_mage", cache_max_shards=1)
    with AutoregressiveReplaySession(replay_config, backend=backend, engine=SimpleNamespace(job_tag="black_mage")) as session:
        after = build(session.vocab, session.normalizer)
        assert session.vocab.to_dict() == vocab.to_dict()
        assert after["history_skill_ids"].tolist() == [[vocab.lookup(3577), vocab.lookup(900001), vocab.lookup(0)]]
        assert after["history_skill_ids"][0, -1] > 0
        for name in before:
            if isinstance(before[name], torch.Tensor):
                torch.testing.assert_close(after[name], before[name], atol=0, rtol=0)
        torch.testing.assert_close(backend.raw_logits(after, spec.action_keys), expected, atol=0, rtol=0)


def test_fp16_parity_rounds_real_fp32_softcap_before_host_policy(monkeypatch):
    """真实半精度动作头经 FP32 cap 后，接口舍入会把两个不同分数变为平局。"""
    spec = make_data_spec()
    model = CausalPolicyModel(
        spec,
        ModelConfig(d_model=8, n_layers=1, n_heads=2, num_kv_heads=1,
                    ff_dim=16, dropout=0.0, logit_softcap=15.0),
        vocab_size=3,
    ).half()
    with torch.no_grad():
        model.output_head.weight.zero_()
        model.output_head.weight[:, 0].copy_(torch.tensor([8.9296875, 8.9375]))
    hidden = torch.zeros((1, 8), dtype=torch.float16)
    hidden[:, 0] = 1.0
    # CPU 测试只复用真实动作读出，避免为设备选择与完整主干启动 CUDA。
    reference = PyTorchPolicyBackend.__new__(PyTorchPolicyBackend)
    reference.precision = "float16"
    reference.input_device = torch.device("cpu")
    reference.execution_provider = "PyTorch:cpu"
    reference._bf16_float_compute = False
    reference._fp16_output_quantization = False
    reference.model = lambda _batch: {"logits": model.compute_action_logits(hidden)}
    reference._start_measurement = lambda: 0.0
    reference._finish_measurement = lambda _started: None
    reference.data_spec = spec
    reference.model_config = model.config
    reference.input_contract = SimpleNamespace(to_dict=lambda: {"version": 1})
    reference.vocab_entries = ((100, 1), (200, 2))
    reference.repetition = RepetitionConfig(mode="blacklist", skills=("second",), penalty=.003)
    monkeypatch.setattr(backends, "autocast_context", lambda *_args: nullcontext())
    batch = {"action_legal_mask": torch.ones((1, 2), dtype=torch.bool),
             "action_keys": [list(spec.action_keys)], "history_action_keys": [["second"]]}
    ordinary_logits = reference.raw_logits(batch, spec.action_keys)
    expected = 15.0 * torch.tanh(torch.tensor([[8.9296875, 8.9375]]) / 15.0)
    assert ordinary_logits.dtype == torch.float32
    torch.testing.assert_close(ordinary_logits, expected, rtol=0, atol=0)
    rounded = ordinary_logits.half().float()
    assert ordinary_logits.argmax().item() == 1
    assert rounded.argmax().item() == 0
    compared = SimpleNamespace(
        data_spec=spec, input_contract=reference.input_contract,
        repetition=reference.repetition, vocab_entries=reference.vocab_entries,
        source_path="fake.onnx", input_device=torch.device("cpu"),
        execution_provider="CPUExecutionProvider",
        raw_logits=lambda *_args: rounded,
    )
    with pytest.raises(AssertionError, match="reference_top1='second'.*compared_top1='first'"):
        compare_backend_logits(reference, compared, batch, spec.action_keys, tolerance=.005)
    reference.enable_fp16_output_quantization()
    comparison = compare_backend_logits(reference, compared, batch, spec.action_keys, tolerance=0.0)
    assert comparison["top1_match"] and comparison["top3_set_match"]
    assert comparison["max_abs_diff"] == 0.0
    penalty_inputs = []
    apply_penalty = repetition_module.apply_repetition_penalty

    def record_penalty(logits, values, config):
        penalty_inputs.append(logits.detach().clone())
        return apply_penalty(logits, values, config)

    monkeypatch.setattr(repetition_module, "apply_repetition_penalty", record_penalty)
    parity = ParityPolicyBackend(reference, compared, tolerance=0.0)
    torch.testing.assert_close(parity.raw_logits(batch, spec.action_keys), rounded, rtol=0, atol=0)
    assert parity.rows[0]["passed"] and parity.rows[0]["final_selection_match"]
    assert parity.rows[0]["reference_final_action"] == "first"
    assert len(penalty_inputs) == 2  # 双方各在量化后执行一次宿主惩罚。
    for values in penalty_inputs:
        torch.testing.assert_close(values, rounded, rtol=0, atol=0)
    # 量化只属于参考后端，没有改动正式模型的 FP32 softcap。
    torch.testing.assert_close(model.compute_action_logits(hidden), ordinary_logits, rtol=0, atol=0)
    with pytest.raises(ValueError, match="fresh FP16 reference"):
        reference.enable_fp16_output_quantization()


@pytest.mark.parametrize("precision", ("float32", "bf16"))
def test_fp16_output_quantization_rejects_other_reference_precisions(precision):
    reference = PyTorchPolicyBackend.__new__(PyTorchPolicyBackend)
    reference.precision = precision
    reference._fp16_output_quantization = False
    with pytest.raises(ValueError, match="fresh FP16 reference"):
        reference.enable_fp16_output_quantization()
    assert reference._fp16_output_quantization is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_bf16_float_compute_reference_keeps_quantized_checkpoint_weights(tmp_path):
    from ccg_models_export.contracts.contract import (
        TENSOR_INPUT_NAMES,
        CapacityContract,
        make_inputs,
    )

    from tests._onnx_export_fixtures import _write_small_checkpoint

    checkpoint = tmp_path / "model.pt"
    data_spec, input_contract = _write_small_checkpoint(checkpoint)
    reference = PyTorchPolicyBackend(
        checkpoint,
        device="cuda",
        use_kv_cache=False,
        precision="bf16",
    )
    original_bf16 = next(reference.model.parameters()).detach().clone()
    reference.enable_bf16_float_compute()
    promoted = next(reference.model.parameters()).detach()
    assert promoted.dtype == torch.float32
    assert torch.equal(promoted, original_bf16.float())

    inputs = make_inputs(
        data_spec,
        CapacityContract(context_capacity=12),
        state_layout=input_contract.schema.state_layout(data_spec.action_keys),
        vocab_size=8,
        scene_valid=1,
        history_valid=1,
        dtype=torch.bfloat16,
        seed=7,
    )
    batch = {
        name: value.cuda()
        for name, value in zip(TENSOR_INPUT_NAMES, inputs, strict=True)
    }
    batch["action_legal_mask"] = torch.ones(
        (1, data_spec.num_actions), dtype=torch.bool, device="cuda"
    )
    logits = reference.raw_logits(batch, data_spec.action_keys)
    assert logits.dtype == torch.float32
    assert torch.equal(logits, logits.bfloat16().float())
    with pytest.raises(ValueError, match="fresh BF16 reference"):
        reference.enable_bf16_float_compute()


def test_backend_parity_failure_reports_compared_logits_and_actions():
    class FakeBackend:
        def __init__(self, logits):
            self.logits = logits

        def raw_logits(self, _batch, _action_keys):
            return self.logits

    with pytest.raises(AssertionError) as error:
        compare_backend_logits(
            FakeBackend(torch.tensor([[1.0, 2.0, 3.0]])),
            FakeBackend(torch.tensor([[4.0, 2.0, 1.0]])),
            {},
            ("fire_iii", "fire_iv", "blizzard_iii"),
        )
    message = str(error.value)
    assert "fire_iii" in message
    assert "reference_logit=1.00000000" in message
    assert "compared_logit=4.00000000" in message
    assert "reference_top1='blizzard_iii'" in message
    assert "compared_top1='fire_iii'" in message


def test_parity_fixed_capacity_batch_stays_on_reference_device(tmp_path):
    """固定容量 batch 必须与 PT reference 同 device，避免 CUDA device mismatch。"""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from ccg_models_export import TENSOR_INPUT_NAMES, CapacityContract
    from ccg_models_export.contracts.contract import make_inputs, slice_dynamic_inputs
    from ccg_models_export.contracts.deployment_contract import TensorSpec
    from ccg_models_replay.backends import _require_tensor

    from tests._onnx_export_fixtures import _write_small_checkpoint

    checkpoint = tmp_path / "model.pt"
    data_spec, _input_contract = _write_small_checkpoint(checkpoint)
    reference = PyTorchPolicyBackend(
        checkpoint,
        device="cuda",
        use_kv_cache=False,
    )
    contract = CapacityContract(context_capacity=12)
    dynamic_inputs = slice_dynamic_inputs(
        make_inputs(
            data_spec,
            contract,
            state_layout=_input_contract.schema.state_layout(data_spec.action_keys),
            vocab_size=8,
            scene_valid=2,
            history_valid=3,
            dtype=torch.float32,
            seed=4242,
        ),
        scene_valid=2,
        history_valid=3,
    )
    live_batch = dict(zip(TENSOR_INPUT_NAMES, dynamic_inputs, strict=True))
    live_batch.update(
        {
            "action_legal_mask": torch.ones(
                (1, data_spec.num_actions), dtype=torch.bool
            ),
            "action_keys": [list(data_spec.action_keys)],
            "history_action_keys": [["fire_iii", "fire_iv", "fire_iv"]],
        }
    )

    b, s, h = 1, 3, 4
    sd, bd, fd, xd = data_spec.state_dim, data_spec.base_state_dim, data_spec.skill_feature_dim, data_spec.scene_dim

    def tensor_inputs():
        return (
            TensorSpec("scene_vectors", "tensor(float)", (b, s, xd), ""),
            TensorSpec("scene_types", "tensor(int64)", (b, s), ""),
            TensorSpec("scene_mask", "tensor(bool)", (b, s), ""),
            TensorSpec("history_skill_ids", "tensor(int64)", (b, h), ""),
            TensorSpec("history_skill_features", "tensor(float)", (b, h, fd), ""),
            TensorSpec("history_state_vectors", "tensor(float)", (b, h, sd), ""),
            TensorSpec("history_state_null_mask", "tensor(bool)", (b, h, bd), ""),
            TensorSpec("history_mask", "tensor(bool)", (b, h), ""),
            TensorSpec("current_state_vectors", "tensor(float)", (b, sd), ""),
            TensorSpec("current_state_null_mask", "tensor(bool)", (b, bd), ""),
            TensorSpec("history_state_reset_mask", "tensor(bool)", (b, h, bd), ""),
            TensorSpec("current_state_reset_mask", "tensor(bool)", (b, bd), ""),
            TensorSpec("history_dead_positions", "tensor(int64)", (b, contract.dead_capacity), ""),
            TensorSpec("history_dead_mask", "tensor(bool)", (b, contract.dead_capacity), ""),
        )

    fake_contract = SimpleNamespace(
        capacity=contract,
        tensor_inputs=tensor_inputs,
        validate_tensor_inputs=lambda _inputs: None,
    )
    seen_device = {}

    def fake_raw_logits(batch, action_keys):
        seen_device["device"] = _require_tensor(batch, "scene_vectors").device
        return torch.tensor([[0.1, 0.2, 0.3]], dtype=torch.float32)

    compared = SimpleNamespace(
        name="fake-ort",
        source_path=tmp_path / "fake.onnx",
        input_device=torch.device("cpu"),
        data_spec=reference.data_spec,
        input_contract=reference.input_contract,
        repetition=reference.repetition,
        vocab_entries=reference.vocab_entries,
        execution_provider="CPUExecutionProvider",
        contract=fake_contract,
        raw_logits=fake_raw_logits,
        configure_cache=lambda enabled: None,
        metrics=lambda: None,
    )
    parity = ParityPolicyBackend(reference, compared, tolerance=1e-4)
    logits = parity.raw_logits(live_batch, data_spec.action_keys)

    assert logits.shape == (1, data_spec.num_actions)
    assert seen_device["device"].type == reference.input_device.type


def test_backend_measurement_retains_bounded_samples(monkeypatch):
    monkeypatch.setattr(backends, "_process_peak_working_set_bytes", lambda: 123)
    monkeypatch.setattr(backends, "perf_counter", lambda: 1.0)
    backend = backends._MeasuredBackend()
    for index in range(5000):
        backend._finish_measurement(0 if index == 0 else 0.5)
    metrics = backend.metrics()
    assert len(backend._latencies_ms) == 4096
    assert metrics.calls == 5000
    assert metrics.latency_ms_max == 1000
    assert metrics.latency_ms_p50 == 500
    assert metrics.to_dict()["scope"] == "backend_lifetime"
    assert metrics.to_dict()["memory_scope"] == "process_and_torch_device_peak"


def test_linux_peak_memory_is_reported_in_bytes(monkeypatch):
    import resource

    monkeypatch.setattr(resource, "getrusage", lambda _: SimpleNamespace(ru_maxrss=42))
    assert backends._process_peak_working_set_bytes() == 42 * 1024


@pytest.mark.parametrize("precision", ["float32", "float16", "bf16"])
def test_same_canonical_compact_training_live_and_onnx_host_encode_identically(tmp_path, precision):
    """同一真实状态机上下文经三条消费链路，只允许部署目标 dtype 引入舍入。"""
    from dataclasses import asdict

    from ccg_models_export import TENSOR_INPUT_NAMES
    from ccg_models_export.contracts.contract import CapacityContract
    from ccg_models_export.contracts.deployment_contract import DeploymentContract
    from ccg_models_export.policy.policy import _build_batch
    from ccg_models_replay.backends import build_fixed_ort_inputs
    from ccg_models_replay.context import LiveBatchBuilder, SceneTemplateProvider

    from common.policy.data import ModelInputContract
    from grpo.storage import GrpoDecision, GrpoRolloutStore
    from tests.training._common_fixtures import _TEST_TRAINING_PAYLOADS

    source = make_demo_pt(
        tmp_path,
        ["fire_iii", "fire_iv", "blizzard_iii", "blizzard_iv", "fire_iii", "fire_iv"],
        fight_id="same_canonical",
    )
    dataset = make_dataset(
        [source], context_capacity=9, max_history=4, history_reset_keep=2,
        float_dtype=torch.float32, int_dtype=torch.int32,
    )
    payload = _TEST_TRAINING_PAYLOADS[source.resolve()]
    spec = DataSpec.from_dataset(dataset)
    vocab = SkillVocab.build_from_job_tag(spec.job_tag)
    config = ModelConfig(
        d_model=16, n_layers=1, n_heads=2, num_kv_heads=1, ff_dim=32,
        dropout=0.0, context_capacity=9, history_reset_keep=2,
    )
    encoder = ContextEncoder(dataset.normalizer, dataset.schema, layout=dataset.state_layout)
    scene_provider = SceneTemplateProvider(
        next(dataset.iter_source_readers()),
    )
    builder = LiveBatchBuilder(
        backend=None, vocab=vocab, normalizer=dataset.normalizer,
        schema=dataset.schema, skill_feature_names=spec.skill_feature_names,
        scene_provider=scene_provider, device=torch.device("cpu"), max_history=4,
        model_config=config, action_keys=spec.action_keys, action_is_gcd=spec.action_is_gcd,
    )
    contract = DeploymentContract.create(
        precision=precision, capacity=CapacityContract(context_capacity=9),
        data_spec=spec,
        input_contract=ModelInputContract.from_training(
            skill_vocab=vocab, data_spec=spec, schema=dataset.schema, normalizer=dataset.normalizer,
        ),
        model_config=asdict(config), repetition_config={}, vocab_entries=tuple(vocab),
        capacity_report={
            "semantic_sha256": "0" * 64, "context_capacity": 9,
            "evidence": {"fixture": "same_real_canonical"},
        },
        embedding_vocab_size=vocab.size(),
    )
    store = GrpoRolloutStore(tmp_path / "rollouts", iteration=1, input_contract=contract.input_contract)
    saw_overflow = False
    for index, row in enumerate(payload["samples"]):
        raw = TrainingCollator()([dataset[index]])
        assert "history_bank_state_abs_values" in raw
        assert "history_skill_ids" not in raw
        training = encoder.encode(raw)
        canonical = row["context"]
        saw_overflow |= canonical["history_cursor"] > int(training["history_mask"].sum())
        live, keys = builder.build_from_canonical(canonical, gcd_phase=True, max_history=4)
        assert tuple(keys) == spec.action_keys
        for name in TENSOR_INPUT_NAMES:
            torch.testing.assert_close(training[name], live[name], rtol=0, atol=0, msg=name)
        assert builder.context_metadata == {"history_cursor": canonical["history_cursor"]}
        assert int(live["history_mask"].sum()) == int(training["history_mask"].sum())
        assert not {"history_cursor", "history_window_start", "history_window_length"} & live.keys()

        # prepared 输入原样经过 GRPO 文件头契约保存和恢复，不建立另一套 schema。
        entry = store.write_trajectory(
            scene_json_path=source, decisions=(GrpoDecision(
                batch=live, context_metadata=builder.context_metadata, action_keys=tuple(keys),
                action_index=0, old_logprob=0.0,
            ),), ppg=0.0, greedy_ppg=0.0, reward=0.0,
        )
        restored = store._load_decisions(entry.path)[0]
        for name in TENSOR_INPUT_NAMES:
            torch.testing.assert_close(restored.batch[name], training[name], rtol=0, atol=0, msg=name)

        # 宿主仅补 padding 和转目标精度；图适配器直接接收 prepared tensor，不再次差分。
        fixed = build_fixed_ort_inputs(live, contract)
        adapted = _build_batch(*fixed)
        for name, tensor in zip(TENSOR_INPUT_NAMES, fixed, strict=True):
            assert adapted[name] is tensor
            expected = training[name].to(dtype=tensor.dtype)
            actual = tensor[:, :expected.shape[1]] if name.startswith(("scene_", "history_")) else tensor
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=name)
        history_length = training["history_mask"].shape[1]
        assert adapted["history_state_null_mask"][:, history_length:].all()
        assert not adapted["history_state_reset_mask"][:, history_length:].any()
    assert saw_overflow


def test_context_encoder_prunes_expired_scenes_before_onnx_padding(tmp_path):
    """读侧删除过期场景后进入八槽部署图；宿主只接收紧凑或右补齐输入。"""
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from ccg_models_export import TENSOR_INPUT_NAMES
    from ccg_models_export.export.checkpoint import load_policy_contracts
    from ccg_models_export.runtime.tensor_runtime import run_ort_tensors
    from ccg_models_replay.backends import (
        _to_fixed_capacity_batch,
        build_fixed_ort_inputs,
    )

    from common.policy.data.contracts.context_fields import MODEL_INPUT_FIELDS_BY_NAME
    from tests._onnx_export_fixtures import (
        _write_small_checkpoint,
        _write_small_profile,
    )

    checkpoint, profile = tmp_path / "model.pt", tmp_path / "profile.json"
    spec, input_contract = _write_small_checkpoint(checkpoint)
    saved = torch.load(checkpoint, weights_only=True)
    # profile 最多 3 个场景，加上 2 条完整历史和当前状态正好占满 8 个 token。
    saved["model_config"].update(context_capacity=8, history_reset_keep=2)
    torch.save(saved, checkpoint)
    _write_small_profile(profile)
    contracts = load_policy_contracts(
        checkpoint_path=checkpoint, deployment_profile_path=profile, precision="float32",
    )
    schema = input_contract.schema
    encoder = ContextEncoder(
        input_contract.create_normalizer(), schema,
        layout=schema.state_layout(spec.action_keys),
    )
    current = torch.tensor([[9.0, 10.0, 8000.0]])
    raw = {
        "history_skill_ids": torch.zeros((1, 0), dtype=torch.long),
        "history_skill_features": torch.zeros((1, 0, spec.skill_feature_dim)),
        "history_state_abs_values": torch.zeros((1, 0, spec.base_state_dim)),
        "history_state_delta_values": torch.zeros((1, 0, spec.base_state_dim)),
        "history_state_null_mask": torch.zeros((1, 0, spec.base_state_dim), dtype=torch.bool),
        "history_state_delta_reset_mask": torch.zeros((1, 0, spec.base_state_dim), dtype=torch.bool),
        "history_state_skill_state": torch.zeros((1, 0, 6 * spec.num_actions), dtype=torch.float32),
        "history_mask": torch.zeros((1, 0), dtype=torch.bool),
        "history_dead_positions": torch.zeros((1, 0), dtype=torch.long),
        "history_dead_mask": torch.zeros((1, 0), dtype=torch.bool),
        "current_state_abs_values": current,
        "current_state_delta_values": current.clone(),
        "current_state_null_mask": torch.zeros_like(current, dtype=torch.bool),
        "current_state_delta_reset_mask": torch.ones_like(current, dtype=torch.bool),
        "current_state_skill_state": torch.zeros((1, 6 * spec.num_actions), dtype=torch.float32),
        "scene_abs_values": torch.tensor([[[8, 10, 2], *[[9 + i, 12 + i, 3] for i in range(7)]]], dtype=torch.float32),
        "scene_types": torch.zeros((1, 8), dtype=torch.long),
        "scene_mask": torch.ones((1, 8), dtype=torch.bool),
        "action_legal_mask": torch.ones((1, spec.num_actions), dtype=torch.bool),
    }
    policy = contracts.policy
    model_path = tmp_path / "model.onnx"
    session = None
    for anchor, scene_count in ((10, 7), (15, 3), (18, 0)):
        current[0, :2] = torch.tensor([anchor - 1, anchor])
        raw["current_state_delta_values"] = current.clone()
        original = {name: value.clone() for name, value in raw.items()}
        batch = encoder.encode(raw)
        assert batch["scene_mask"].shape == (1, scene_count)
        assert batch["scene_mask"].all()
        for name, value in raw.items():
            torch.testing.assert_close(value, original[name], rtol=0, atol=0, msg=name)
        fixed = build_fixed_ort_inputs(batch, contracts.deployment_contract)
        reference_batch = _to_fixed_capacity_batch(batch, contracts.deployment_contract, device=torch.device("cpu"))
        # parity 的固定右 padding 再经一次适配时，所有字段保持不变。
        repeated = build_fixed_ort_inputs(reference_batch, contracts.deployment_contract)
        fixed_named = dict(zip(TENSOR_INPUT_NAMES, fixed, strict=True))
        assert int(fixed_named["scene_mask"].sum()) == scene_count
        assert not fixed_named["scene_vectors"][:, scene_count:].any()
        assert not fixed_named["scene_types"][:, scene_count:].any()
        for name, actual in zip(TENSOR_INPUT_NAMES, repeated, strict=True):
            torch.testing.assert_close(actual, fixed_named[name], rtol=0, atol=0, msg=name)
            expected = batch[name]
            prefix = fixed_named[name][:, :expected.shape[1]] if name.startswith(("scene_", "history_")) else fixed_named[name]
            torch.testing.assert_close(prefix, expected, rtol=0, atol=0, msg=name)
        with torch.no_grad():
            expected_logits = policy(*(batch[name] for name in TENSOR_INPUT_NAMES))
            host_logits = policy(*fixed)
        torch.testing.assert_close(host_logits, expected_logits, rtol=1e-5, atol=1e-6)
        if session is None:
            torch.onnx.export(
                policy, fixed, model_path, input_names=TENSOR_INPUT_NAMES, output_names=("raw_logits",),
                opset_version=18, dynamo=True, external_data=False,
            )
            session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        actual_logits, = run_ort_tensors(session, fixed_named)
        torch.testing.assert_close(actual_logits, expected_logits, rtol=1e-5, atol=1e-6)

    # 宿主不再修复手工传入的中间空洞或超出运输轴的场景。
    invalid_mask = dict(reference_batch, scene_mask=torch.tensor([[True, False, True, False, False, False, False]]))
    with pytest.raises(ValueError, match="scene_mask must use contiguous right padding"):
        build_fixed_ort_inputs(invalid_mask, contracts.deployment_contract)
    oversized = dict(reference_batch)
    for name, value in tuple(oversized.items()):
        field = MODEL_INPUT_FIELDS_BY_NAME.get(name)
        if field is not None and field.sequence_group == "scene":
            oversized[name] = torch.cat((value, torch.full_like(value[:, :1], field.padding_value)), dim=1)
    oversized["scene_mask"][:, :7] = True
    with pytest.raises(ValueError, match="live scene exceeds ONNX capacity"):
        build_fixed_ort_inputs(oversized, contracts.deployment_contract)
    overflow = dict(oversized, scene_mask=torch.ones_like(oversized["scene_mask"]))
    for adapt in (
        lambda: build_fixed_ort_inputs(overflow, contracts.deployment_contract),
        lambda: _to_fixed_capacity_batch(overflow, contracts.deployment_contract, device=torch.device("cpu")),
    ):
        with pytest.raises(ValueError, match="context_capacity"):
            adapt()
    mismatched = dict(reference_batch, scene_types=reference_batch["scene_types"][:, :-1])
    with pytest.raises(ValueError, match="scene axis differs from scene_mask"):
        build_fixed_ort_inputs(mismatched, contracts.deployment_contract)
