"""验证真实决策标签和职业状态。"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from ccg_contracts.data_spec import DataSpec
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
        "metadata": [{"fight_id": "fight-1", "step": 7}],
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


def test_compact_causal_analysis_preserves_gathered_skill_ids_and_absolute_state_labels(monkeypatch, tmp_path):
    """职业标签取未归一化的绝对状态，历史图使用正式编码器还原的技能身份。"""
    from ccg_config.policy import ModelConfig
    from ccg_data.collator import TrainingCollator
    from ccg_data.encoding.context_encoding import ContextEncoder

    from common.policy.model import CausalPolicyModel
    from tests.training._common_fixtures import make_dataset, make_demo_pt

    source = make_demo_pt(tmp_path, ["fire_iii", "fire_iv", "blizzard_iii"], fight_id="compact_analysis")
    dataset = make_dataset([source], max_history=4, history_reset_keep=2)
    samples = [dataset[index] for index in range(len(dataset))]
    raw_batch = TrainingCollator()(samples)
    assert "history_bank_skill_ids" in raw_batch
    assert "history_skill_ids" not in raw_batch
    data_spec = DataSpec.from_dataset(dataset)
    model = CausalPolicyModel(
        data_spec,
        ModelConfig(d_model=16, n_layers=1, n_heads=2, num_kv_heads=1, ff_dim=32,
                    dropout=0.0, context_capacity=17, history_reset_keep=2),
        vocab_size=SkillVocab.build_from_job_tag(data_spec.job_tag).size(),
    ).eval()
    layout = dataset.schema.state_layout(data_spec.action_keys)
    encoder = ContextEncoder(dataset.normalizer, dataset.schema, layout=layout)
    runtime = analysis_context.ModelAnalysisContext(
        model=model, dataset=dataset, data_spec=data_spec, device=torch.device("cpu"),
        checkpoint_path=tmp_path / "checkpoint.pt", source_path=source,
        output_dir=tmp_path, vocab=SkillVocab.build_from_job_tag(data_spec.job_tag), precision="float32",
        context_encoder=encoder,
    )
    context = features.extract_layer_features(runtime, max_samples=len(dataset), max_tokens=512, batch_size=len(dataset))
    mp_index = layout.base_feature_keys.index("request_state.mp")
    mp = context.decision_metadata["mp_bucket"]
    np.testing.assert_array_equal(mp, raw_batch["current_state_abs_values"][:, mp_index].numpy())
    assert np.nanmax(mp) > 1.0
    prepared = encoder.encode(raw_batch)
    expected_ids = prepared["history_skill_ids"][prepared["history_mask"]].numpy()
    captured = {}
    monkeypatch.setattr(history_embedding, "_plot_history_embedding",
                        lambda values, ids, names, kind, path: captured.update({kind: ids}))
    history_embedding.plot_history_embeddings(context, batch_size=len(dataset))
    assert set(captured) == {"skill", "state"}
    for ids in captured.values():
        np.testing.assert_array_equal(ids, expected_ids)
