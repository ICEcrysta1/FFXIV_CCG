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
from ccg_models_analysis.outputs import attention as attention_output
from matplotlib.colors import Normalize


def test_model_analysis_attention_output_and_main(monkeypatch, tmp_path, make_analysis_context):
    color_norm = attention_output._attention_color_norm()
    assert isinstance(color_norm, Normalize)
    assert float(color_norm(0.25)) == pytest.approx(0.25)
    row_relative = attention_output._row_relative_attention(
        np.array([[0.1, 0.3, 0.6], [0.01, 0.02, 0.03]], dtype=np.float32),
        np.array([[False, False, False], [False, True, False]]),
    )
    np.testing.assert_allclose(row_relative, [[1 / 6, 0.5, 1.0], [1 / 3, 0.0, 1.0]])

    standard_context = make_analysis_context(tmp_path / "standard")
    standard_context.output_dir.mkdir(parents=True)
    standard_context.dataset = [
        {
            "scene_abs_values": [[0.0]],
            "history_skill_ids": [1, 2],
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
    monkeypatch.setattr(attention_output, "TrainingCollator", lambda: (lambda _samples: {}))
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

    fake_context = SimpleNamespace(
        checkpoint_path=tmp_path / "checkpoint.pt",
        source_path=tmp_path / "data.json",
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
        dataset=[1, 2, 3],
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
    monkeypatch.setattr(analysis_main, "resolve_policy_cache_dir", lambda _job: tmp_path / ".cache")
    runtime_calls = []
    monkeypatch.setattr(
        analysis_main,
        "load_model_analysis_context",
        lambda **kwargs: runtime_calls.append(kwargs) or fake_context,
    )
    feature_calls = []
    monkeypatch.setattr(
        analysis_main,
        "extract_layer_features",
        lambda runtime, **kwargs: feature_calls.append(runtime) or fake_context,
    )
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
        "--action", "analysis", "--raw-json", str(fake_context.source_path),
        "--output", str(output_dir), "--max-samples", "0",
        "--loss-landscape", "--device", "cpu",
    ]) == 0
    metadata = read_json(output_dir / "analysis_metadata.json")
    assert metadata["job_tag"] == "black_mage"
    assert metadata["loss_landscape"]["enabled"] is True
    assert metadata["loss_landscape"]["resolution"] == 31
    assert metadata["precision"] == "float32"
    assert metadata["layer_current_state_counts"] == [1]
    assert feature_calls == [fake_context]
    assert len(runtime_calls) == 1
    assert runtime_calls[0]["precision"] == "float32"
    assert runtime_calls[0]["device_name"] == "cpu"
    assert runtime_calls[0]["job_tag"] == "black_mage"
    assert runtime_calls[0]["model_variant"] == "artzip"
    assert runtime_calls[0]["source_path"] == fake_context.source_path
    assert runtime_calls[0]["checkpoint_path"] == tmp_path / "best.pt"
    assert runtime_calls[0]["cache_shard_size"] == 64
    assert runtime_calls[0]["cache_max_shards"] == 3

    assert menu.main([
        "--action", "analysis", "--raw-json", str(fake_context.source_path),
        "--loss-landscape-only", "--output", str(output_dir), "--checkpoint", str(fake_context.checkpoint_path),
    ]) == 0
    assert feature_calls == [fake_context]
    assert len(runtime_calls) == 2
    assert runtime_calls[1]["device_name"] == "auto"
    assert runtime_calls[1]["checkpoint_path"] == fake_context.checkpoint_path
