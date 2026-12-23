"""验证历史技能身份、当前状态和决策标签。"""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ccg_models_analysis import common as analysis_common
from ccg_models_analysis.job_labels import decision_state_labels
from ccg_models_analysis.job_labels.black_mage import (
    decision_state_labels as black_mage_labels,
)
from ccg_models_analysis.token_metadata import build_token_metadata

from common.policy.data import DataSpec, SkillVocab
from common.policy.model.layers.input_encoder import ROLE_SCENE, ROLE_SKILL, ROLE_STATE


@pytest.mark.parametrize(("label_index", "potency", "gcd_type"), [(0, 290.0, "GCD"), (1, 0.0, "oGCD")])
def test_model_analysis_metadata_and_black_mage_fallbacks(
    label_index, potency, gcd_type, make_analysis_schema,
):
    layout = make_analysis_schema().state_layout(("a", "b"))
    samples = [{"metadata": {"fight_id": "fight-1", "step": 7}}]
    batch = {
        "history_skill_ids": torch.tensor([[9, 0]], dtype=torch.int32),
        "history_mask": torch.tensor([[True, False]]),
        "action_legal_mask": torch.tensor([[True, False]]),
        "current_state_abs_values": torch.tensor([[0.0, 1.0, 5000.0, 0.0]]),
        "current_state_null_mask": torch.zeros((1, 4), dtype=torch.bool),
        "label_index": torch.tensor([label_index]),
    }
    encoded = {
        "role_ids": torch.tensor([[ROLE_SCENE, ROLE_STATE, ROLE_SKILL, ROLE_STATE, ROLE_SKILL, ROLE_STATE]]),
        "current_state_positions": torch.tensor([5]),
        "history_skill_positions": torch.tensor([[2, 4]]),
    }
    metadata = build_token_metadata(
        samples, batch=batch, encoded=encoded, layout=layout,
        job_tag="black_mage", logits=np.array([[3.0, 1.0]]),
        action_potencies=(290.0, 0.0), action_is_gcd=(True, False),
    )
    assert "fight_id" not in metadata
    assert "label_legal" not in metadata
    assert metadata["skill_id"][0, 2] == 9
    assert metadata["skill_id"][0, 4] == -1
    assert metadata["skill_id"][0, 5] == -1
    assert metadata["potency"][0, 5] == potency
    assert metadata["gcd_type"][0, 5] == gcd_type
    assert np.isnan(metadata["potency"][0, :5]).all()
    assert set(metadata["gcd_type"][0, :5]).isdisjoint({"GCD", "oGCD"})
    assert metadata["label_rank"][0, 5] == 1.0 + label_index
    assert metadata["model_logit"][0, 5] == (3.0, 1.0)[label_index]
    assert metadata["prediction_index"][0, 5] == 0
    assert np.isnan(metadata["label_rank"][0, 1])
    assert decision_state_labels("machinist", 0, batch=batch, layout=layout)[0] == "unknown"
    missing_layout = SimpleNamespace(group_slices={}, base_groups=())
    assert black_mage_labels(0, batch=batch, layout=missing_layout)[0] == "unknown"
    missing_values = dict(batch)
    missing_values["current_state_null_mask"] = torch.ones((1, 4), dtype=torch.bool)
    elemental, mp = black_mage_labels(0, batch=missing_values, layout=layout)
    assert elemental == "neutral"
    assert np.isnan(mp)


def test_compact_causal_analysis_preserves_gathered_skill_ids_and_absolute_state_labels(monkeypatch, tmp_path):
    """正式 compact collator 分析必须同时读取已 gather 的历史身份和未归一化的当前状态。"""
    from common.policy.config import ModelConfig
    from common.policy.data.encoding.context_encoding import ContextEncoder
    from common.policy.model import CausalPolicyModel
    from tests.training._common_fixtures import make_dataset, make_demo_pt
    from training import TrainingCollator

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
    runtime = SimpleNamespace(
        model=model, dataset=dataset, data_spec=data_spec, device=torch.device("cpu"),
        checkpoint_path=tmp_path / "checkpoint.pt", source_path=source,
        output_dir=tmp_path, vocab=SimpleNamespace(), precision="float32", autocast=nullcontext,
        context_encoder=encoder,
    )
    captured = []

    def capture_metadata(samples, **kwargs):
        result = build_token_metadata(samples, **kwargs)
        captured.append((kwargs["batch"], kwargs["encoded"], result))
        return result

    monkeypatch.setattr(analysis_common, "_load_model_analysis_context", lambda **_kwargs: runtime)
    monkeypatch.setattr(analysis_common, "build_token_metadata", capture_metadata)
    context = analysis_common.load_analysis_context(
        checkpoint_path=runtime.checkpoint_path, source_path=source,
        raw_root=tmp_path, cache_dir=tmp_path / ".cache", max_history=4,
        cache_shard_size=1, cache_max_shards=1, output_dir=tmp_path,
        max_samples=len(dataset), max_tokens=512, batch_size=len(dataset),
        device_name="cpu", precision="float32",
    )
    assert len(captured) == 1
    metadata_batch, encoded, metadata = captured[0]
    prepared = encoder.encode(raw_batch)
    torch.testing.assert_close(metadata_batch["history_skill_ids"], prepared["history_skill_ids"])
    torch.testing.assert_close(metadata_batch["current_state_abs_values"], raw_batch["current_state_abs_values"])
    player_group = next(group for group in layout.base_groups if group.group_key == "player_state")
    request_mp_index = player_group.feature_keys.index("request_state.mp")
    player_slice = layout.group_slices["player_state"]
    for index, position in enumerate(encoded["current_state_positions"].tolist()):
        expected_mp = raw_batch["current_state_abs_values"][index, player_slice][request_mp_index].item()
        assert metadata["mp_bucket"][index, position] == pytest.approx(expected_mp)
        history_positions = encoded["history_skill_positions"][index]
        valid = prepared["history_mask"][index]
        np.testing.assert_array_equal(
            metadata["skill_id"][index, history_positions[valid].numpy()],
            prepared["history_skill_ids"][index, valid].numpy(),
        )
    assert np.nanmax(context.layer_metadata[0]["mp_bucket"]) > 1.0
