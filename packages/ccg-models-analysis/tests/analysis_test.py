"""验证注意力图输出、统一分析入口和损失曲面元数据。"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from ccg_cli import menu
from ccg_config.json import read_json
from ccg_kernels.pytorch.backend import torch
from ccg_models.input_encoder import ROLE_SCENE, ROLE_SKILL, ROLE_STATE
from ccg_models_analysis import analysis as analysis_main
from ccg_models_analysis.context import AnalysisAction, AnalysisScenario
from ccg_models_analysis.outputs import attention as attention_output


def test_model_analysis_attention_output(monkeypatch, tmp_path, make_analysis_context):
    standard_context = make_analysis_context(tmp_path / "standard")
    standard_context.output_dir.mkdir(parents=True)
    standard_context.dataset = [
        {
            "scene_mask": torch.ones((1, 1), dtype=torch.bool),
            "history_mask": torch.ones((1, 2), dtype=torch.bool),
            "history_dead_mask": torch.zeros((1, 0), dtype=torch.bool),
        }
    ]

    class StandardFakeAttentionModel:
        @staticmethod
        def trace(_batch):
            role_ids = torch.tensor([[ROLE_SCENE, ROLE_STATE, ROLE_SKILL, ROLE_STATE, ROLE_SKILL, ROLE_STATE]])
            attention_mask = torch.zeros((6, 6), dtype=torch.bool)
            attention_mask[2, 0] = True
            padding_mask = torch.zeros((1, 6), dtype=torch.bool)
            attention = torch.ones((1, 2, 6, 6), dtype=torch.float32) / 6.0
            return SimpleNamespace(
                encoded={
                    "attention_mask": attention_mask,
                    "padding_mask": padding_mask,
                    "role_ids": role_ids,
                },
                attentions=(attention, attention * 2.0),
            )

    standard_context.model = StandardFakeAttentionModel()
    monkeypatch.setattr(attention_output, "analysis_batches", lambda *_args: iter(({},)))
    with pytest.raises(ValueError, match="steps"):
        attention_output.plot_standard_attention_outputs(standard_context, steps=0)
    standard_paths = attention_output.plot_standard_attention_outputs(
        standard_context,
        steps=1,
    )
    assert [path.name for path in standard_paths] == [
        "08_attention_matrix_by_layer.png",
        "09_attention_matrix_last_layer_heads.png",
    ]
    assert all(path.is_file() for path in standard_paths)
    assert set(standard_context.output_dir.iterdir()) == set(standard_paths)


def test_model_analysis_reports_sample_counts_and_batch_size(monkeypatch, tmp_path):
    fake_context = SimpleNamespace(
        checkpoint_path=tmp_path / "checkpoint.pt",
        data_spec=SimpleNamespace(
            job_tag="black_mage",
            num_actions=2,
            state_dim=15,
            base_state_dim=3,
            scene_dim=1,
            skill_feature_dim=1,
        ),
        device=torch.device("cpu"),
        precision="float32",
        rollout_batch_size=1,
        dataset=[1, 2, 3],
        scenarios=(AnalysisScenario("fru_01", 480.0, 2.5, 2.0, (AnalysisAction(0.0, "fire_iii"),), 3),),
        layer_vectors=[np.zeros((2, 2))],
        decision_metadata={"step_index": np.array([0])},
    )
    output_dir = tmp_path / "main-output"
    output_dir.mkdir(parents=True)
    monkeypatch.setattr(analysis_main, "resolve_policy_model", lambda _path: (tmp_path / "config.yaml", "black_mage", "artzip"))
    monkeypatch.setattr(analysis_main, "resolve_policy_checkpoint_path", lambda output_dir: output_dir / "best.pt")
    monkeypatch.setattr(analysis_main, "load_policy_config", lambda _path: {
        "output_dir": str(tmp_path),
        "model": {"d_model": -1},
        "training": {"max_files": 0, "compiled_cache_shard_size": 64, "compiled_cache_max_shards": 3},
    })
    runtime_calls = []
    monkeypatch.setattr(
        analysis_main,
        "load_model_analysis_context",
        lambda **kwargs: runtime_calls.append(kwargs) or fake_context,
    )
    feature_calls = []

    def extract_features(runtime, *, max_samples, **_kwargs):
        feature_calls.append(runtime)
        return SimpleNamespace(**(vars(runtime) | {"dataset": runtime.dataset[:max_samples]}))

    monkeypatch.setattr(analysis_main, "extract_layer_features", extract_features)
    monkeypatch.setattr(analysis_main, "configure_matplotlib", lambda: None)
    monkeypatch.setattr(analysis_main, "plot_hidden_statistics", lambda _context: [tmp_path / "hidden.png"] * 2)
    monkeypatch.setattr(analysis_main, "plot_layer_pca", lambda _context: [tmp_path / "pca.png"])
    monkeypatch.setattr(
        analysis_main,
        "plot_standard_attention_outputs",
        lambda _context, **kwargs: (tmp_path / "matrix.png", tmp_path / "heads.png"),
    )
    monkeypatch.setattr(analysis_main, "plot_skill_embedding", lambda _context: tmp_path / "skill.png")
    monkeypatch.setattr(analysis_main, "plot_history_embeddings", lambda _context, **kwargs: (
        tmp_path / "history_skill.png", tmp_path / "history_state.png",
    ))
    monkeypatch.setattr(
        analysis_main,
        "plot_loss_landscape",
        lambda _context, **kwargs: [tmp_path / "loss.png", tmp_path / "loss.npz"],
    )
    assert menu.main([
        "--action", "analysis",
        "--output", str(output_dir), "--max-samples", "1",
        "--loss-landscape", "--loss-landscape-max-samples", "3", "--device", "cpu",
    ]) == 0
    metadata = read_json(output_dir / "analysis_metadata.json")
    assert metadata["job_tag"] == "black_mage"
    assert metadata["loss_landscape"]["enabled"] is True
    assert metadata["loss_landscape"]["resolution"] == 31
    assert metadata["loss_landscape"]["sample_count"] == 3
    assert metadata["precision"] == "float32"
    assert metadata["rollout_batch_size"] == 1
    assert metadata["num_samples"] == 1
    assert metadata["retained_samples"] == 3
    assert metadata["layer_current_state_counts"] == [1]
    assert metadata["sample_source"] == "benchmark_mixed_self_rollout"
    assert metadata["analysis_scenario_id"] == "fru_01"
    assert metadata["scenarios"][0]["decision_count"] == 1
    assert read_json(output_dir / "action_sequences.json")["scenarios"][0]["actions"] == [
        {"timestamp": 0.0, "action_key": "fire_iii"},
    ]
    assert feature_calls == [fake_context]
    assert len(runtime_calls) == 1
    assert runtime_calls[0]["precision"] == "float32"
    assert runtime_calls[0]["device_name"] == "cpu"
    assert runtime_calls[0]["job_tag"] == "black_mage"
    assert runtime_calls[0]["model_variant"] == "artzip"
    assert runtime_calls[0]["checkpoint_path"] == tmp_path / "best.pt"
    assert runtime_calls[0]["batch_size"] == 16
    assert runtime_calls[0]["max_samples"] == 3

    assert menu.main([
        "--action", "analysis",
        "--loss-landscape-only", "--output", str(output_dir), "--checkpoint", str(fake_context.checkpoint_path),
        "--max-samples", "0", "--attention-steps", "0", "--max-tokens", "0",
    ]) == 0
    assert feature_calls == [fake_context]
    assert len(runtime_calls) == 2
    assert runtime_calls[1]["device_name"] == "auto"
    assert runtime_calls[1]["checkpoint_path"] == fake_context.checkpoint_path
    assert runtime_calls[1]["max_samples"] == 0
    metadata = read_json(output_dir / "analysis_metadata.json")
    assert metadata["num_samples"] == 0
    assert metadata["retained_samples"] == 3
    assert metadata["loss_landscape"]["enabled"]
    assert metadata["loss_landscape"]["sample_count"] == 3


@pytest.mark.parametrize(("options", "message"), [
    (["--attention-steps", "0"], "attention steps must be positive"),
    (["--max-tokens", "0"], "max tokens must be positive"),
    (["--loss-landscape", "--loss-landscape-resolution", "4"], "resolution must be an odd integer"),
    (["--loss-landscape-only", "--loss-landscape-radius", "nan"], "radius must be finite"),
    (["--batch-size", "101"], "must be an integer between 1 and 100"),
])
def test_model_analysis_rejects_invalid_options_before_replay(monkeypatch, tmp_path, capsys, options, message):
    monkeypatch.setattr("ccg_models_analysis.context.safe_torch_load", lambda _path: pytest.fail("不应读取模型"))

    assert menu.main(["--action", "analysis", "--output", str(tmp_path), *options]) == 1
    assert message in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []
