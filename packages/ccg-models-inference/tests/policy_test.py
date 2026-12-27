"""模型权重加载、设备回退和张量前向。"""

import pytest
from ccg_contracts.context_fields import MODEL_INPUT_NAMES
from ccg_contracts.repetition import RepetitionConfig
from ccg_fixtures.model import make_batch, write_small_checkpoint
from ccg_kernels.mtp.prediction import MultiTokenPrediction
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.execution import autocast_context, move_batch
from ccg_kernels.pytorch.serialization import safe_torch_load, write_pt
from ccg_models.checkpoint import ModelCheckpoint
from ccg_models.model import CausalPolicyModel
from ccg_models.repetition import prepare_repetition_penalty
from ccg_models_inference import policy as inference
from ccg_models_inference.policy import PolicyInference


@pytest.mark.parametrize(("device_type", "precision"), [
    ("cpu", "bf16"),
    pytest.param("cuda", "bf16", marks=pytest.mark.skipif(
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False),
        reason="需要支持原生 BF16 的 CUDA 设备",
    )),
])
def test_shared_model_reuses_live_weights_and_skips_training_auxiliaries(tmp_path, monkeypatch, device_type, precision):
    device = torch.device("cpu") if device_type == "cpu" else torch.device("cuda", torch.cuda.current_device())
    monkeypatch.setattr(inference, "preferred_torch_device", lambda: device)
    checkpoint = tmp_path / "model.pt"
    spec, contract = write_small_checkpoint(checkpoint)
    payload = safe_torch_load(checkpoint)
    payload.update(training_precision=precision, training_parameter_precision="float32")
    payload["model_config"]["dropout"] = 0.2
    write_pt(checkpoint, payload)
    saved = ModelCheckpoint.from_mapping(payload)
    repetition = RepetitionConfig(mode="blacklist", skills=(spec.action_keys[0],), penalty=3.0)
    model, _ = saved.load_model(device=device, precision="float32", repetition=repetition)
    model.mtp = MultiTokenPrediction(saved.config, depth=1).to(device=device)
    model.mtp.register_forward_pre_hook(lambda *_args: pytest.fail("张量推理不得执行训练 MTP"))
    model.train()
    policy = PolicyInference.from_model(model, data_spec=spec, input_contract=contract, precision=precision)
    assert policy._model is model
    assert policy.input_device == device
    assert policy.precision == ("float32" if device_type == "cpu" else "bf16")
    assert model.training and model.mtp.training

    batch = make_batch(spec, history_length=1)
    with pytest.raises(RuntimeError, match="evaluation mode"):
        policy.raw_logits(batch)
    assert model.training and model.mtp.training

    model.eval()
    expected = PolicyInference(checkpoint).raw_logits(batch)
    actual = policy.raw_logits({**batch, "mtp_targets": torch.zeros((1, 1), dtype=torch.long)})
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.device == device and not actual.requires_grad
    assert model.output_head.weight.dtype == torch.float32 and model.repetition is repetition

    with torch.inference_mode(), autocast_context(device, policy.precision):
        analysis_logits = model(move_batch(prepare_repetition_penalty(batch, repetition), device))["logits"]
    torch.testing.assert_close(analysis_logits[:, 0], actual[:, 0] - repetition.penalty, rtol=0, atol=0)
    torch.testing.assert_close(analysis_logits[:, 1:], actual[:, 1:], rtol=0, atol=0)


def test_checkpoint_runs_encoded_batch_on_cpu_when_cuda_is_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    checkpoint = tmp_path / "model.pt"
    spec, _ = write_small_checkpoint(checkpoint)
    saved = safe_torch_load(checkpoint)
    saved.update(training_precision="bf16", training_parameter_precision="bf16")
    saved["run_config"] = {"repetition": {"mode": "unknown"}}
    write_pt(checkpoint, saved)

    policy = PolicyInference(checkpoint)
    inputs = make_batch(spec, scene_length=1, history_length=1)
    batch = {name: inputs[name] for name in MODEL_INPUT_NAMES}
    expected = policy.raw_logits(batch)
    inputs = make_batch(spec, batch_size=2, scene_length=1, history_length=1)
    logits = policy.raw_logits({name: inputs[name] for name in MODEL_INPUT_NAMES})
    torch.testing.assert_close(logits, expected.expand(2, -1))
    assert policy.input_device.type == "cpu"
    assert policy.precision == "float32"
    assert policy.data_spec.action_keys == spec.action_keys
    assert logits.device == policy.input_device and logits.dtype == torch.float32
    assert logits.shape == (2, spec.num_actions) and torch.isfinite(logits).all()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        torch.testing.assert_close(policy.raw_logits(batch), expected, rtol=0, atol=0)
    caller_fields = {
        "decision_rows": torch.tensor([0, 0]),
        "decision_offsets": torch.tensor([0, 0]),
        "action_legal_mask": torch.zeros((1, spec.num_actions), dtype=torch.bool),
    }
    torch.testing.assert_close(policy.raw_logits({**batch, **caller_fields}), expected, rtol=0, atol=0)
    for field in ("scene_mask", "scene_vectors", "history_skill_ids"):
        with pytest.raises(ValueError, match=f"{field} must have shape"):
            policy.raw_logits({**batch, field: batch[field].flatten()})
    with pytest.raises(ValueError, match="at least one sample"):
        policy.raw_logits({name: tensor[:0] for name, tensor in batch.items()})


def test_trajectory_slots_follow_rows_through_reordering_replacement_and_reset(tmp_path, monkeypatch):
    monkeypatch.setattr(inference, "preferred_torch_device", lambda: torch.device("cpu"))
    checkpoint = tmp_path / "model.pt"
    spec, _ = write_small_checkpoint(checkpoint)
    policy = PolicyInference(checkpoint)
    first, second, replacement = (policy.new_trajectory() for _ in range(3))
    batch = make_batch(spec, batch_size=2, history_length=2)
    batch["history_state_vectors"][1].add_(0.25)

    torch.testing.assert_close(policy.raw_logits(batch, trajectories=(first, second)), policy.raw_logits(batch))
    original = first._cache
    assert second._cache is original
    assert (first._row, second._row) == (0, 1)

    reversed_batch = {name: batch[name].flip(0) for name in MODEL_INPUT_NAMES}
    reversed_batch["current_state_vectors"].add_(0.125)
    torch.testing.assert_close(
        policy.raw_logits(reversed_batch, trajectories=(second, first)), policy.raw_logits(reversed_batch),
    )
    assert (first._row, second._row) == (1, 0)
    first_cache = first._cache

    torch.testing.assert_close(
        policy.raw_logits(reversed_batch, trajectories=(second, replacement)), policy.raw_logits(reversed_batch),
    )
    assert first._cache is first_cache
    assert second._cache is replacement._cache
    reset = make_batch(spec, history_length=0, scene_length=1)
    torch.testing.assert_close(policy.raw_logits(reset, trajectories=(second,)), policy.raw_logits(reset))
    assert first._cache is first_cache
    assert second._cache is not replacement._cache

    with pytest.raises(ValueError, match="distinct"):
        policy.raw_logits(batch, trajectories=(first, first))
    foreign = PolicyInference(checkpoint).new_trajectory()
    with pytest.raises(ValueError, match="another policy"):
        policy.raw_logits(batch, trajectories=(first, foreign))


def test_borrowed_weight_update_invalidates_trajectory_cache(tmp_path):
    checkpoint = tmp_path / "model.pt"
    spec, contract = write_small_checkpoint(checkpoint)
    saved = ModelCheckpoint.from_mapping(safe_torch_load(checkpoint))
    model, _ = saved.load_model(device=torch.device("cpu"))
    policy = PolicyInference.from_model(model, data_spec=spec, input_contract=contract, precision="float32")
    trajectory = policy.new_trajectory()
    batch = make_batch(spec, history_length=2)
    policy.raw_logits(batch, trajectories=(trajectory,))
    generation = trajectory._generation
    with torch.no_grad():
        next(model.encoder.parameters()).add_(0.125)

    torch.testing.assert_close(policy.raw_logits(batch, trajectories=(trajectory,)), policy.raw_logits(batch))
    assert trajectory._generation > generation


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 流")
def test_trajectory_cache_is_rebuilt_when_the_cuda_stream_changes(tmp_path):
    checkpoint = tmp_path / "model.pt"
    spec, _ = write_small_checkpoint(checkpoint)
    policy = PolicyInference(checkpoint)
    trajectory = policy.new_trajectory()
    batch = make_batch(spec, history_length=2)
    first_stream = torch.cuda.current_stream(policy.input_device)
    other_stream = torch.cuda.Stream(device=policy.input_device)
    cached = []
    registration = policy._model.register_forward_pre_hook(
        lambda _model, _args, kwargs: cached.append(kwargs["kv_cache"]), with_kwargs=True,
    )
    try:
        policy.raw_logits(batch, trajectories=(trajectory,))
        policy.raw_logits(batch, trajectories=(trajectory,))
        other_stream.wait_stream(first_stream)
        with torch.cuda.stream(other_stream):
            policy.raw_logits(batch, trajectories=(trajectory,))
        first_stream.wait_stream(other_stream)
    finally:
        registration.remove()
    assert cached[0] is None and cached[1] is not None and cached[2] is None


def test_checkpoint_does_not_inherit_default_dtype_or_device(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    checkpoint = tmp_path / "model.pt"
    spec, _ = write_small_checkpoint(checkpoint)
    batch = make_batch(spec)
    expected = PolicyInference(checkpoint).raw_logits(batch)
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        with torch.device("meta"):
            policy = PolicyInference(checkpoint)
    finally:
        torch.set_default_dtype(previous_dtype)

    torch.testing.assert_close(policy.raw_logits(batch), expected, rtol=0, atol=0)


def test_cuda_weight_transfer_oom_reloads_original_weights_on_cpu(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    spec, _ = write_small_checkpoint(checkpoint)
    batch = make_batch(spec)
    monkeypatch.setattr(inference, "preferred_torch_device", lambda: torch.device("cpu"))
    expected = PolicyInference(checkpoint).raw_logits(batch)
    monkeypatch.setattr(inference, "preferred_torch_device", lambda: torch.device("cuda:2"))

    def exhaust_device_memory(model, *, device):
        assert device == torch.device("cuda:2")
        with torch.no_grad():
            model.output_head.weight.zero_()
        raise torch.cuda.OutOfMemoryError("device memory exhausted")

    monkeypatch.setattr(CausalPolicyModel, "to", exhaust_device_memory)
    policy = PolicyInference(checkpoint)
    move_batch = inference.move_batch

    def move_to_cpu(inputs, device, *, non_blocking):
        assert device == torch.device("cpu") and not non_blocking
        return move_batch(inputs, device, non_blocking=non_blocking)

    monkeypatch.setattr(inference, "move_batch", move_to_cpu)

    assert policy.input_device == torch.device("cpu")
    torch.testing.assert_close(policy.raw_logits(batch), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("training_parameter_precision", "float64"),
        ("training_parameter_precision", "bf16"),
        ("training_parameter_precision", None),
        ("training_precision", "unknown"),
        ("training_precision", None),
    ],
)
def test_checkpoint_rejects_invalid_precision_even_without_cuda(tmp_path, monkeypatch, key, value):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    path = tmp_path / "model.pt"
    write_small_checkpoint(path)
    saved = safe_torch_load(path)
    if value is None:
        del saved[key]
    else:
        saved[key] = value
    write_pt(path, saved)
    with pytest.raises(ValueError, match=key):
        PolicyInference(path)
