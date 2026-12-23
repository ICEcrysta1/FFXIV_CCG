"""特征投影、标签和采样预算。"""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
from ccg_kernels.pytorch.backend import torch
from ccg_models_analysis import context as analysis_context
from ccg_models_analysis import features, token_metadata
from ccg_models_analysis.features import pca_projection, skill_name_by_vocab_id
from ccg_models_analysis.outputs import pca_layers as pca_output

from common.policy.model.layers.input_encoder import ROLE_SCENE, ROLE_SKILL, ROLE_STATE


def test_pca_projection_returns_coordinates_and_explained_variance():
    values = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [1.0, 2.0, 0.0],
        ]
    )

    coordinates, explained = pca_projection(values, 3)

    assert coordinates.shape == (4, 3)
    assert explained.shape == (3,)
    assert np.isclose(explained.sum(), 1.0)
    assert explained[0] >= explained[1] >= explained[2]
    with pytest.raises(ValueError, match="at least 3 rows"):
        pca_projection(np.zeros((2, 3)), 3)


def test_skill_labels_use_chinese_names_from_project_config():
    class Vocab:
        @staticmethod
        def size():
            return 3

        @staticmethod
        def reverse_lookup(vocab_id):
            return {1: 0, 2: 152}[vocab_id]

    context = type(
        "AnalysisContext",
        (),
        {
            "dataset": [object()],
            "data_spec": type("DataSpec", (), {"job_tag": "black_mage"})(),
            "vocab": Vocab(),
        },
    )()

    assert skill_name_by_vocab_id(context) == {1: "空输出", 2: "爆炎"}


def test_empty_features_keep_shape_and_dtype():
    empty_vectors = features._concat_arrays(
        [], empty_shape=(0, 0), dtype=np.float32
    )
    empty_roles = features._concat_arrays(
        [], empty_shape=(0,), dtype=np.int64
    )
    empty_metadata = features._concat_arrays(
        [], empty_shape=(0,), dtype=object
    )
    assert empty_vectors.shape == (0, 0)
    assert empty_vectors.dtype == np.float32
    assert empty_roles.shape == (0,)
    assert empty_roles.dtype == np.int64
    assert empty_metadata.shape == (0,)
    assert empty_metadata.dtype == object


def test_real_causal_trace_loads_metadata_and_keeps_current_query_under_token_cap(
    monkeypatch, tmp_path, make_analysis_schema,
):
    """完整分析入口必须兼容真实 trace 和附加历史身份元数据。"""
    from tests.training._causal_fixtures import make_kv_batch, make_kv_model

    model = make_kv_model()
    sample = {"metadata": {"fight_id": "real-trace", "step": 0}}
    batch = make_kv_batch(1)
    batch["current_state_abs_values"] = batch["current_state_vectors"][:, :model.data_spec.base_state_dim]
    schema = make_analysis_schema(model.data_spec.action_keys, include_mp=False)
    layout = schema.state_layout(model.data_spec.action_keys)
    batch["label_index"] = torch.tensor([0])
    batch["metadata"] = [sample["metadata"]]
    runtime = SimpleNamespace(
        model=model, dataset=SimpleNamespace(schema=schema),
        data_spec=model.data_spec, device=torch.device("cpu"),
        checkpoint_path=tmp_path / "checkpoint.pt", source_path=tmp_path / "source.json",
        output_dir=tmp_path, vocab=SimpleNamespace(), precision="float32", autocast=nullcontext,
        encode_batch=lambda batch: batch, context_encoder=SimpleNamespace(layout=layout),
    )
    class Dataset:
        def __init__(self):
            self.schema = schema
        def __len__(self):
            return 1
        def __getitem__(self, _index):
            return sample
    runtime.dataset = Dataset()
    monkeypatch.setattr(analysis_context, "TrainingCollator", lambda: (lambda _samples: batch))
    context = features.extract_layer_features(runtime, max_samples=1, max_tokens=1, batch_size=1)
    expected_logit = model(batch)["logits"][0, 0].item()
    assert context.token_roles.tolist() == [token_metadata.ROLE_CURRENT_STATE]
    metadata = context.decision_metadata
    assert set(metadata) == set(token_metadata.ANALYSIS_FEATURES)
    assert metadata["model_logit"][0] == pytest.approx(expected_logit, rel=1e-6, abs=1e-6)
    layer_projections, query_projections = pca_output._build_pca_cache(context)
    assert layer_projections[0][0].shape == (1, 3)
    assert query_projections[0][0].shape == (1, 2)
    assert np.isfinite(query_projections[0][0]).all()


@pytest.mark.parametrize(("batch_size", "max_tokens"), [(1, 4), (2, 6), (3, 8)])
def test_analysis_token_budget_covers_late_decisions_and_keeps_metadata_aligned(monkeypatch, tmp_path, batch_size, max_tokens):
    """前批次即使足以填满总预算，后续决策也必须进入分析并保留对应元数据。"""
    def collate(samples):
        return {
            "sample_ids": torch.tensor([sample["id"] for sample in samples]),
            "current_state_abs_values": torch.zeros((len(samples), 1)),
        }

    def trace(batch, *, collect_attention):
        assert not collect_attention
        size = len(batch["sample_ids"])
        hidden = batch["sample_ids"].float()[:, None, None].expand(-1, 4, 2).clone()
        hidden += torch.arange(4)[None, :, None] * 0.01
        return SimpleNamespace(
            hidden=hidden, layer_hidden=(hidden,),
            encoded={
                "role_ids": torch.tensor([[ROLE_SCENE, ROLE_STATE, ROLE_SKILL, ROLE_STATE]]).expand(size, -1),
                "valid": torch.ones((size, 4), dtype=torch.bool),
                "current_state_position": 3,
            },
        )

    model = SimpleNamespace(
        encoder=SimpleNamespace(layers=(object(),)), trace=trace,
        score_hidden=lambda _encoded, hidden, _batch: torch.zeros((len(hidden), 2)),
    )
    runtime = SimpleNamespace(
        checkpoint_path=tmp_path / "checkpoint.pt", source_path=tmp_path / "source.json",
        output_dir=tmp_path, model=model, dataset=[{"id": index} for index in range(4)],
        data_spec=SimpleNamespace(job_tag="black_mage", action_keys=("a", "b"), action_is_gcd=(True, False)),
        vocab=None, device=torch.device("cpu"),
        precision="float32", autocast=nullcontext,
        encode_batch=lambda batch: batch, context_encoder=SimpleNamespace(layout=None),
    )
    monkeypatch.setattr(features, "load_project_config", lambda **_kwargs: SimpleNamespace(
        system=SimpleNamespace(skills=()),
        job=SimpleNamespace(skills=(SimpleNamespace(key="a", potency=100), SimpleNamespace(key="b", potency=200))),
    ))
    monkeypatch.setattr(analysis_context, "TrainingCollator", lambda: collate)
    monkeypatch.setattr(features, "build_decision_metadata", lambda batch, **_kwargs: {
        feature: batch["sample_ids"].numpy() for feature in token_metadata.ANALYSIS_FEATURES
    })
    context = features.extract_layer_features(runtime, max_samples=4, max_tokens=max_tokens, batch_size=batch_size)
    assert len(context.layer_vectors[0]) == max_tokens
    current = context.token_roles == token_metadata.ROLE_CURRENT_STATE
    assert current.sum() == 4
    np.testing.assert_array_equal(context.decision_metadata["step_index"], np.arange(4))
    np.testing.assert_allclose(context.layer_vectors[0][current, 0], np.arange(4) + 0.03, atol=1e-6)
