"""模型权重加载、设备回退和张量前向。"""

import pytest
from ccg_contracts.context_fields import MODEL_INPUT_NAMES
from ccg_fixtures.model import make_batch, write_small_checkpoint
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.serialization import safe_torch_load, write_pt
from ccg_models_inference import backends


def test_checkpoint_runs_encoded_batch_on_cpu_when_cuda_is_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    checkpoint = tmp_path / "model.pt"
    spec, _ = write_small_checkpoint(checkpoint)
    saved = safe_torch_load(checkpoint)
    saved.update(training_precision="bf16", training_parameter_precision="bf16")
    write_pt(checkpoint, saved)

    backend = backends.load_backend(checkpoint)
    inputs = make_batch(spec, scene_length=1, history_length=1)
    batch = {name: inputs[name] for name in MODEL_INPUT_NAMES}
    expected = backend.raw_logits(batch, spec.action_keys)
    inputs = make_batch(spec, batch_size=2, scene_length=1, history_length=1)
    logits = backend.raw_logits({name: inputs[name] for name in MODEL_INPUT_NAMES}, spec.action_keys)
    torch.testing.assert_close(logits, expected.expand(2, -1))
    assert backend.input_device.type == "cpu"
    assert backend.precision == "float32"
    assert logits.shape == (2, spec.num_actions) and torch.isfinite(logits).all()
    dense_fields = {
        "decision_rows": torch.tensor([0, 0]),
        "decision_offsets": torch.tensor([0, 0]),
    }
    torch.testing.assert_close(backend.raw_logits({**batch, **dense_fields}, spec.action_keys), expected)
    with pytest.raises(ValueError, match="action order"):
        backend.raw_logits(batch, tuple(reversed(spec.action_keys)))
    for field in ("scene_mask", "scene_vectors", "history_skill_ids"):
        with pytest.raises(ValueError, match=f"{field} must have shape"):
            backend.raw_logits({**batch, field: batch[field].flatten()}, spec.action_keys)
    for field in ("scene_types", "history_skill_ids"):
        with pytest.raises(ValueError, match=f"{field} out of range"):
            backend.raw_logits({**batch, field: torch.full_like(batch[field], 5000)}, spec.action_keys)
    over_capacity = make_batch(spec, scene_length=12, history_length=1)
    with pytest.raises(ValueError, match="exceeds model.context_capacity=12"):
        backend.raw_logits(over_capacity, spec.action_keys)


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
        backends.load_backend(path)
