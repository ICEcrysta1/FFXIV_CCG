"""模型权重加载、设备回退和张量前向。"""

import pytest
from ccg_contracts.context_fields import MODEL_INPUT_NAMES
from ccg_fixtures.model import make_batch, write_small_checkpoint
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.serialization import safe_torch_load, write_pt
from ccg_models.model import CausalPolicyModel
from ccg_models_inference import policy as inference
from ccg_models_inference.policy import PolicyInference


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
    [("training_parameter_precision", "float64"), ("training_precision", "unknown")],
)
def test_checkpoint_rejects_invalid_precision_even_without_cuda(tmp_path, monkeypatch, key, value):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    path = tmp_path / "model.pt"
    write_small_checkpoint(path)
    saved = safe_torch_load(path)
    saved[key] = value
    write_pt(path, saved)
    with pytest.raises(ValueError, match=key):
        PolicyInference(path)
