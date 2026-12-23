"""验证损失曲面计算、精度、缓存与参数恢复。"""

from __future__ import annotations

import json
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
from ccg_kernels.pytorch.backend import nn, torch
from ccg_kernels.pytorch.precision import model_dtype
from ccg_models_analysis.outputs import loss_landscape as loss_output


def test_loss_landscape_directions_are_filter_normalized_and_orthogonal():
    weight = torch.tensor(
        [
            [1.0, 2.0, 3.0, 4.0],
            [2.0, -1.0, 0.5, 3.0],
        ],
        dtype=torch.float32,
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(123)

    direction_x, direction_y = loss_output._filter_normalized_orthogonal_pair(
        weight,
        generator=generator,
    )

    expected_norms = torch.linalg.vector_norm(weight.double(), dim=1)
    np.testing.assert_allclose(
        torch.linalg.vector_norm(direction_x, dim=1).numpy(),
        expected_norms.numpy(),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        torch.linalg.vector_norm(direction_y, dim=1).numpy(),
        expected_norms.numpy(),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        (direction_x * direction_y).sum(dim=1).numpy(),
        np.zeros(2),
        atol=1e-12,
    )


@pytest.mark.parametrize(("precision", "parameter_precision"), [
    ("float32", "float32"),
    ("bf16", "bf16"),
    ("float16", "float16"),
    ("bf16", "float32"),
    ("float16", "float32"),
])
def test_loss_landscape_exports_every_layer_and_restores_parameters(
    monkeypatch, tmp_path, precision, parameter_precision,
):
    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_encoder = nn.Linear(2, 2)
            self.encoder = nn.Module()
            self.encoder.layers = nn.ModuleList(
                [
                    nn.Linear(2, 2),
                    nn.Linear(2, 2),
                ]
            )
            self.output_head = nn.Linear(2, 2)

        def forward(self, batch):
            hidden = batch["features"]
            hidden = torch.tanh(self.encoder.layers[0](hidden))
            logits = self.encoder.layers[1](hidden)
            return {"logits": logits}

    model = TinyModel()
    model.encoder.to(dtype=model_dtype(parameter_precision))
    model.output_head.to(dtype=model_dtype(parameter_precision))
    model.train()
    initial_state = {
        name: value.detach().clone()
        for name, value in model.state_dict().items()
    }
    dataset = [
        {"features": torch.tensor([1.0, 0.0]), "label_index": 0},
        {"features": torch.tensor([0.0, 1.0]), "label_index": 1},
        {"features": torch.tensor([1.0, 1.0]), "label_index": 0},
    ]
    context = SimpleNamespace(
        model=model,
        dataset=dataset,
        device=torch.device("cpu"),
        output_dir=tmp_path,
        precision=precision,
        # 使用 CPU autocast 验证报告，避免精度元数据回归依赖 CUDA。
        autocast=lambda: torch.autocast(
            device_type="cpu", dtype=model_dtype(precision), enabled=precision != "float32",
        ),
        encode_batch=lambda batch: batch,
    )

    def collate(samples):
        return {
            "features": torch.stack([sample["features"] for sample in samples]),
            "label_index": torch.tensor(
                [sample["label_index"] for sample in samples],
                dtype=torch.int64,
            ),
        }

    monkeypatch.setattr("ccg_models_analysis.context.TrainingCollator", lambda: collate)
    paths = loss_output.plot_loss_landscape(
        context,
        resolution=3,
        radius=0.1,
        max_samples=3,
        batch_size=2,
        seed=7,
    )

    assert len(paths) == 4
    assert all(path.is_file() for path in paths)
    with np.load(tmp_path / "11_loss_landscape_values.npz") as values:
        assert values["losses"].shape == (2, 3, 3)
        assert values["losses"].dtype == np.float64
        assert np.isfinite(values["losses"]).all()
        np.testing.assert_allclose(
            values["losses"][:, 1, 1],
            np.repeat(values["baseline_loss"], 2),
            rtol=0.0,
            atol=0.0,
        )
    metadata = json.loads((tmp_path / "11_loss_landscape_metadata.json").read_text(encoding="utf-8"))
    assert metadata["precision"] == precision
    assert metadata["model_forward_dtype"] == str(model_dtype(precision)).removeprefix("torch.")
    assert metadata["model_parameter_dtypes"] == {
        "input_encoder": "float32",
        "encoder": str(model_dtype(parameter_precision)).removeprefix("torch."),
        "output_head": str(model_dtype(parameter_precision)).removeprefix("torch."),
    }
    assert metadata["loss_accumulation_dtype"] == "float64"
    assert metadata["layers"][-1]["layer"] == 2
    assert model.training is True
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, initial_state[name], rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"resolution": 4}, "odd integer"),
        ({"radius": 0.0}, "radius"),
        ({"batch_size": 0}, "batch size"),
    ],
)
def test_loss_landscape_rejects_invalid_options(kwargs, message):
    options = {
        "resolution": 3,
        "radius": 0.1,
        "max_samples": 1,
        "batch_size": 1,
    }
    options.update(kwargs)
    with pytest.raises(ValueError, match=message):
        loss_output._validate_options(**options)


@pytest.mark.parametrize("full_attention_residuals", [False, True])
def test_loss_landscape_cached_grid_matches_full_forward(full_attention_residuals):
    from ccg_config.repetition import RepetitionConfig

    from tests.training._causal_fixtures import make_kv_batch, make_kv_model

    torch.manual_seed(19)
    model = make_kv_model(full_attention_residuals=full_attention_residuals)
    if not full_attention_residuals:
        # 使用差异明显的四路系数，确保缓存路径没有丢失跨子层的 pre_mix。
        with torch.no_grad():
            for index, module in enumerate(model.encoder.residual_mix):
                module.scale.copy_(torch.tensor([0.3, -0.2, 0.4]))
                module.base.add_(torch.linspace(-0.4, 0.5, 24) * (index + 1))
    model.repetition = RepetitionConfig(mode="blacklist", skills=("fire_iv",), penalty=2.0)
    first = {key: torch.cat((value, value), dim=0) for key, value in make_kv_batch(3).items()}
    batches = (first, make_kv_batch(1))
    for index, batch in enumerate(batches):
        count = batch["current_state_vectors"].shape[0]
        batch["label_index"] = torch.full((count,), index)
        batch["action_keys"] = [("fire_iii", "fire_iv", "blizzard_iii")] * count
        batch["history_action_keys"] = [("fire_iv",)] * count
    context = SimpleNamespace(model=model, device=torch.device("cpu"), autocast=nullcontext,
                              encode_batch=lambda batch: batch)
    baseline = loss_output._mean_cross_entropy(context, batches)
    coordinates = np.linspace(-0.1, 0.1, 3)
    original = {name: value.clone() for name, value in model.state_dict().items()}
    for layer in model.encoder.layers:
        directions = loss_output._build_layer_directions(layer, seed=7)
        expected = np.empty((3, 3))
        try:
            for iy, y in enumerate(coordinates):
                for ix, x in enumerate(coordinates):
                    loss_output._set_perturbed_parameters(directions, x_value=x, y_value=y)
                    expected[iy, ix] = loss_output._mean_cross_entropy(context, batches)
        finally:
            loss_output._restore_parameters(directions)
        actual = loss_output._evaluate_layer_grid(
            context, batches, directions, coordinates=coordinates,
            baseline_loss=baseline, center_index=1,
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, original[name], rtol=0, atol=0)


def test_loss_landscape_restores_parameters_on_forward_failure(monkeypatch):
    from tests.training._causal_fixtures import make_kv_batch, make_kv_model

    model = make_kv_model()
    batch = make_kv_batch(2)
    batch["label_index"] = torch.tensor([0])
    context = SimpleNamespace(model=model, device=torch.device("cpu"), autocast=nullcontext,
                              encode_batch=lambda batch: batch)
    directions = loss_output._build_layer_directions(model.encoder.layers[1], seed=7)

    def fail(_self):
        raise RuntimeError("deliberate failure")

    monkeypatch.setattr(loss_output._LayerForward, "logits", fail)
    with pytest.raises(RuntimeError, match="deliberate failure"):
        loss_output._evaluate_layer_grid(
            context, (batch,), directions, coordinates=np.linspace(-0.1, 0.1, 3),
            baseline_loss=0, center_index=1,
        )
    for parameter, base in zip(directions.parameters, directions.base_values):
        torch.testing.assert_close(parameter, base, rtol=0, atol=0)
