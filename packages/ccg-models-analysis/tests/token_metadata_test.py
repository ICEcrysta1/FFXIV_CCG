"""验证自回归决策标签和职业状态。"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from ccg_benchmark.inputs import BenchmarkBatchEncoder
from ccg_contracts.schema import SceneWindowSchema
from ccg_contracts.skill_vocab import SkillVocab
from ccg_kernels.pytorch.backend import torch
from ccg_models_analysis import context as analysis_context
from ccg_models_analysis import features, token_metadata
from ccg_models_analysis.outputs import history_embedding
from ccg_models_analysis.token_metadata import build_decision_metadata


@pytest.mark.parametrize(("label_index", "potency", "gcd_type"), [(0, 290.0, "GCD"), (1, 0.0, "oGCD")])
def test_model_analysis_metadata_and_black_mage_fallbacks(
    label_index, potency, gcd_type, make_analysis_schema,
):
    layout = make_analysis_schema().state_layout(("a", "b"))
    batch = {
        "step_index": [7],
        "current_state_abs_values": torch.tensor([[0.0, 1.0, 5000.0, 0.0]]),
        "current_state_null_mask": torch.zeros((1, 4), dtype=torch.bool),
        "label_index": torch.tensor([label_index]),
    }
    options = {
        "layout": layout, "logits": np.array([[3.0, 1.0]]),
        "action_potencies": (290.0, 0.0), "action_is_gcd": (True, False),
    }
    metadata = build_decision_metadata(batch, job_tag="black_mage", **options)
    assert set(metadata) == set(token_metadata.ANALYSIS_FEATURES)
    assert metadata["step_index"].tolist() == [7]
    assert metadata["potency"].tolist() == [potency]
    assert metadata["gcd_type"].tolist() == [gcd_type]
    assert metadata["label_rank"].tolist() == [1 + label_index]
    assert metadata["model_logit"].tolist() == [(3.0, 1.0)[label_index]]
    assert metadata["prediction_index"].tolist() == [0]
    assert metadata["elemental_state"].tolist() == ["UI1"]
    unknown = build_decision_metadata(batch, job_tag="machinist", **options)
    assert unknown["elemental_state"].tolist() == ["unknown"]
    assert np.isnan(unknown["mp_bucket"]).all()
    incomplete = build_decision_metadata(
        batch, job_tag="black_mage", **{**options, "layout": SimpleNamespace(group_slices={})},
    )
    assert incomplete["elemental_state"].tolist() == ["unknown"]
    batch["current_state_null_mask"].fill_(True)
    missing = build_decision_metadata(batch, job_tag="black_mage", **options)
    assert missing["elemental_state"].tolist() == ["neutral"]
    assert np.isnan(missing["mp_bucket"]).all()


def test_rollout_analysis_preserves_skill_ids_and_absolute_state_labels(monkeypatch, tmp_path, make_analysis_schema):
    """职业标签来自决策绝对状态，历史图保持自回归轨迹的技能身份。"""
    from ccg_contracts.policy import ModelConfig
    from ccg_data.encoding.normalizer import Normalizer
    from ccg_fixtures.model import make_data_spec
    from ccg_models.input_contract import ModelInputContract
    from ccg_models.model import CausalPolicyModel

    data_spec = make_data_spec(action_keys=("fire_iii", "fire_iv"), scene_dim=3)
    schema = replace(make_analysis_schema(data_spec.action_keys), scene_windows=(SceneWindowSchema.from_feature_keys(
        context_key="targetable_window_context", scene_type_id=0,
        feature_keys=("start_offset_seconds", "end_offset_seconds", "duration_seconds"),
    ),), skill_history_fields=data_spec.skill_feature_names)
    normalizer = Normalizer()
    normalizer.configure_job_resources(data_spec.job_tag)
    normalizer.register_schema(schema)
    vocab = SkillVocab.from_entries(((152, 1), (3577, 2)))
    contract = ModelInputContract.from_training(data_spec=data_spec, schema=schema, normalizer=normalizer, skill_vocab=vocab)
    config = ModelConfig(d_model=16, n_layers=1, n_heads=2, num_kv_heads=1, ff_dim=32,
                         dropout=0.0, context_capacity=17, history_reset_keep=2)
    model = CausalPolicyModel(data_spec, config, vocab_size=vocab.size()).eval()
    encoder = BenchmarkBatchEncoder(SimpleNamespace(input_contract=contract, data_spec=data_spec, model_config=config))
    scene_end = 20.0
    history_sizes = (1, 2)
    dataset = [{
        "step_index": n, "label_index": n - 1,
        "history_skill_ids": torch.arange(1, n + 1).unsqueeze(0),
        "history_skill_features": torch.zeros((1, n, data_spec.skill_feature_dim)),
        "history_state_abs_values": torch.zeros((1, n, data_spec.base_state_dim)),
        "history_state_delta_values": torch.zeros((1, n, data_spec.base_state_dim)),
        "history_state_null_mask": torch.zeros((1, n, data_spec.base_state_dim), dtype=torch.bool),
        "history_state_delta_reset_mask": torch.zeros((1, n, data_spec.base_state_dim), dtype=torch.bool),
        "history_state_skill_state": torch.zeros((1, n, data_spec.state_dim - data_spec.base_state_dim)),
        "history_mask": torch.ones((1, n), dtype=torch.bool),
        "history_dead_positions": torch.empty((1, 0), dtype=torch.long),
        "history_dead_mask": torch.empty((1, 0), dtype=torch.bool),
        "current_state_abs_values": torch.tensor([[0.0, 1.0, n * 2500.0, n]]),
        "current_state_delta_values": torch.zeros((1, data_spec.base_state_dim)),
        "current_state_null_mask": torch.zeros((1, data_spec.base_state_dim), dtype=torch.bool),
        "current_state_delta_reset_mask": torch.zeros((1, data_spec.base_state_dim), dtype=torch.bool),
        "current_state_skill_state": torch.zeros((1, data_spec.state_dim - data_spec.base_state_dim)),
        "scene_abs_values": torch.tensor([[[0.0, scene_end, scene_end]]]),
        "scene_types": torch.zeros((1, 1), dtype=torch.long), "scene_mask": torch.ones((1, 1), dtype=torch.bool),
    } for n in history_sizes]
    runtime = analysis_context.ModelAnalysisContext(
        model=model, dataset=dataset, data_spec=data_spec, device=torch.device("cpu"),
        checkpoint_path=tmp_path / "checkpoint.pt", output_dir=tmp_path, vocab=vocab, precision="float32",
        batch_encoder=encoder, rollout_batch_size=1, scenarios=(),
    )
    context = features.extract_layer_features(runtime, max_samples=len(dataset), max_tokens=512, batch_size=len(dataset))
    np.testing.assert_array_equal(context.decision_metadata["mp_bucket"], np.array([2500.0, 5000.0]))
    captured = {}
    monkeypatch.setattr(history_embedding, "_plot_history_embedding",
                        lambda values, ids, names, kind, path: captured.update({kind: ids}))
    history_embedding.plot_history_embeddings(context, batch_size=len(dataset))
    assert set(captured) == {"skill", "state"}
    for ids in captured.values():
        np.testing.assert_array_equal(ids, np.array([1, 1, 2]))
