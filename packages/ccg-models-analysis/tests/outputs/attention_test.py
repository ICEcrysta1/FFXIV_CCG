"""验证注意力图中的 token 计数、分组和掩码。"""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest
from ccg_kernels.pytorch.backend import torch
from ccg_models.input_encoder import ROLE_SCENE, ROLE_SKILL, ROLE_STATE
from ccg_models_analysis.outputs import attention as attention_output
from matplotlib.colors import to_rgba


def _sample(scene: int, history: int, deaths: int = 0):
    return {
        "scene_mask": torch.ones((1, scene), dtype=torch.bool),
        "history_mask": torch.ones((1, history), dtype=torch.bool),
        "history_dead_mask": torch.ones((1, deaths), dtype=torch.bool),
        "label_index": 0,
        "step_index": 0,
    }


def test_sample_token_count_counts_scene_history_and_lifecycle_tokens():
    assert attention_output._sample_token_count(_sample(1, 2)) == 6
    assert attention_output._sample_token_count(_sample(3, 2, 1)) == 9


@pytest.mark.parametrize(("scene_count", "history_count"), [(7, 300), (0, 300), (7, 0), (0, 0)])
def test_attention_structure_groups_interleaved_history_without_dense_grid(scene_count, history_count):
    """300 条交错历史也只显示区段边界，当前状态仍单独可辨。"""
    roles = np.array(
        [ROLE_SCENE] * scene_count + [ROLE_STATE, ROLE_SKILL] * history_count + [ROLE_STATE],
    )
    fig, ax = plt.subplots()
    try:
        ax.grid(True)
        attention_output._draw_attention_structure(ax, roles)
        section_count = int(scene_count > 0) + int(history_count > 0) + 1
        assert len(ax.get_xticklabels()) == section_count
        assert len(ax.get_yticklabels()) == section_count
        assert len(ax.lines) == 2 * (section_count - 1) + 1
        assert not any(line.get_visible() for line in (*ax.get_xgridlines(), *ax.get_ygridlines()))
        labels = [label.get_text() for label in ax.get_xticklabels()]
        assert labels[-1] == "current\nstate"
        if scene_count:
            assert labels[0] == f"scene\n{scene_count} tokens"
        if history_count:
            assert f"history: state / skill\n{2 * history_count} tokens" in labels
    finally:
        plt.close(fig)


def test_standard_attention_removes_padding_on_both_axes_without_changing_weights(monkeypatch, tmp_path):
    """绘图裁去 padding 后仍以同一色标显示模型的原始概率。"""
    roles = torch.tensor([[ROLE_SCENE, ROLE_SCENE, ROLE_STATE, ROLE_SKILL, ROLE_STATE, ROLE_SKILL, ROLE_STATE]])
    padding = torch.tensor([[False, True, False, False, True, True, False]])
    blocked = torch.triu(torch.ones((7, 7), dtype=torch.bool), diagonal=1)
    blocked[6, 0] = True
    logits = torch.arange(98, dtype=torch.float32).reshape(1, 2, 7, 7)
    attentions = tuple(
        (logits / scale).masked_fill(blocked, float("-inf")).softmax(dim=-1)
        for scale in (5.0, 10.0)
    )
    representative = _sample(2, 2)

    def collate(samples):
        assert len(samples) == 1 and samples[0] is representative
        return {}

    context = SimpleNamespace(
        dataset=[_sample(1, 0), _sample(2, 1), representative],
        batch_encoder=SimpleNamespace(collate=collate),
        output_dir=tmp_path, device=torch.device("cpu"), encode_batch=lambda batch: batch,
        autocast=nullcontext,
        model=SimpleNamespace(trace=lambda _batch: SimpleNamespace(
            encoded={"role_ids": roles, "padding_mask": padding, "attention_mask": blocked},
            attentions=attentions,
        )),
    )
    captured = {}

    def capture(fig, path):
        captured[path] = [image for ax in fig.axes for image in ax.images]
        plt.close(fig)

    monkeypatch.setattr(attention_output, "save_figure", capture)
    layer_path, head_path = attention_output.plot_standard_attention_outputs(context, steps=2)
    visible = np.array([0, 2, 3, 6])
    mask = blocked.numpy()[np.ix_(visible, visible)]
    expected = tuple(attention[0].numpy()[:, visible, :][:, :, visible] for attention in attentions)
    for path, matrices in ((layer_path, tuple(layer.mean(axis=0) for layer in expected)), (head_path, expected[-1])):
        for image, matrix in zip(captured[path], matrices, strict=True):
            display = image.get_array()
            np.testing.assert_array_equal(np.ma.getmaskarray(display), mask)
            np.testing.assert_array_equal(display.compressed(), matrix[~mask])
            np.testing.assert_array_equal(image.get_cmap().get_bad(), to_rgba("#d0d0d0"))
            assert image.get_clim() == (1e-5, 1.0)
            scale = image.norm(np.ma.array(
                [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 0.0],
                mask=[False] * 8 + [True],
            ))
            np.testing.assert_allclose(scale.compressed(), [0.0, 0.0, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            assert scale.mask[-1]
            assert image.origin == "upper"
            assert image.axes.get_xlabel().startswith("Key tokens")
            assert image.axes.get_ylabel().startswith("Query tokens")
            assert [tick.get_text() for tick in image.axes.get_xticklabels()] == [
                "scene\n1 tokens", "history: state / skill\n2 tokens", "current\nstate",
            ]
