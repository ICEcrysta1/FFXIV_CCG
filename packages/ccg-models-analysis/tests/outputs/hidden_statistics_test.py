"""验证隐藏层、主成分和嵌入图的统计值与 PNG 输出。"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from ccg_models_analysis import common as analysis_common
from ccg_models_analysis.outputs import hidden_statistics as hidden_output
from ccg_models_analysis.outputs import history_embedding as history_output
from ccg_models_analysis.outputs import pca_layers as pca_output
from ccg_models_analysis.outputs import skill_embedding as skill_output


def test_model_analysis_outputs_generate_pngs(
    monkeypatch, tmp_path, make_analysis_context, make_history_input_encoding,
):
    context = make_analysis_context(tmp_path)
    context.output_dir.mkdir(parents=True)
    monkeypatch.setattr(skill_output, "skill_name_by_vocab_id", lambda _context: {
        1: "爆炎", 2: "炽炎", 3: "冰封", 4: "悖论"
    })
    monkeypatch.setattr(history_output, "skill_name_by_vocab_id", lambda _context: {
        1: "爆炎", 2: "炽炎", 3: "冰封", 4: "悖论"
    })

    norm_values = {}
    original_hidden_save = hidden_output.save_figure

    def record_norms(fig, path, **kwargs):
        if path.name == "04_layer_norm_by_role.png":
            norm_values.update(
                (artist.get_label(), artist.lines[0].get_ydata(orig=False))
                for artist in fig.axes[0].containers
            )
        original_hidden_save(fig, path, **kwargs)

    monkeypatch.setattr(hidden_output, "save_figure", record_norms)
    original_roles = [roles.copy() for roles in context.layer_roles]
    paths = hidden_output.plot_hidden_statistics(context)
    assert all(path.is_file() for path in paths)
    assert list(norm_values) == list(analysis_common.ROLE_NAMES.values())
    np.testing.assert_allclose(norm_values["history state"], np.sqrt([2.0, 3.25]))
    np.testing.assert_allclose(norm_values["current state"], [
        (np.sqrt(2.0) + np.sqrt(3.0)) / 2,
        (np.sqrt(3.25) + np.sqrt(4.75)) / 2,
    ])
    role_points = {}
    original_save = pca_output.save_figure

    def record_roles(fig, path, **kwargs):
        if path.name in {"02_layers_pca_2d.png", "03_layers_pca_3d.png"}:
            role_points[path.name] = [
                (artist.get_label(), len(artist.get_offsets()))
                for artist in fig.axes[0].collections
            ]
        original_save(fig, path, **kwargs)

    monkeypatch.setattr(pca_output, "save_figure", record_roles)
    pca_paths = pca_output.plot_layer_pca(context)
    assert len(pca_paths) == 2 + len(analysis_common.ANALYSIS_FEATURES)
    assert all(path.is_file() for path in pca_paths)
    pca_names = {path.name for path in pca_paths}
    assert {"02_layers_pca_2d_potency.png", "02_layers_pca_2d_gcd_type.png"} <= pca_names
    assert pca_names.isdisjoint({"02_layers_pca_2d_fight_id.png", "02_layers_pca_2d_label_legal.png"})
    assert pca_output._strongest_pca_axis(
        np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]),
        np.array([1.0, 1.0, 1.0]),
        numeric=True,
    )[1] == 0.0
    assert pca_output._strongest_pca_axis(
        np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 2.0], [0.0, 3.0]]),
        np.array(["a", "a", "b", "b"]),
        numeric=False,
    )[0] == "PC2"
    # 共用 ROLE_STATE 的历史／最新状态必须在两张原图中互斥拆分，每个 token 只画一次。
    for name in ("02_layers_pca_2d.png", "03_layers_pca_3d.png"):
        assert role_points[name] == [
            ("scene", 2), ("history state", 1), ("skill", 1), ("current state", 4),
        ]
    for roles, original in zip(context.layer_roles, original_roles):
        np.testing.assert_array_equal(roles, original)

    skill_path = skill_output.plot_skill_embedding(context)
    assert skill_path.is_file()

    class FakeHistoryEncoder:
        def __call__(self, batch):
            size = batch["history_skill_ids"].shape[0]
            values = torch.arange(size * 2 * 3, dtype=torch.float32).reshape(size, 2, 3)
            return make_history_input_encoding(values, values + 1.0, batch['history_mask'])

    context.model.input_encoder = FakeHistoryEncoder()
    monkeypatch.setattr(history_output, "TrainingCollator", lambda: (lambda samples: {
        "history_skill_ids": torch.tensor([[1, 2] for _ in samples], dtype=torch.int32),
        "history_mask": torch.ones((len(samples), 2), dtype=torch.bool),
    }))
    history_paths = history_output.plot_history_embeddings(context, batch_size=1, max_points=2)
    assert all(path.is_file() for path in history_paths)
    with pytest.raises(ValueError, match="batch size"):
        history_output.plot_history_embeddings(context, batch_size=0)
    with pytest.raises(ValueError, match="at least 2"):
        history_output.plot_history_embeddings(context, max_points=1)
