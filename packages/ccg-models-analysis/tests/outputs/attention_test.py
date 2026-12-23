"""验证注意力图中的 token 计数、分组和掩码。"""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest
from ccg_kernels.pytorch.backend import torch
from ccg_models_analysis.outputs import attention as attention_output

from common.policy.model.layers.input_encoder import ROLE_SCENE, ROLE_SKILL, ROLE_STATE


def test_sample_token_count_requires_mapping_and_sums_distinct_token_groups():
    sample = {"scene_abs_values": [[0.0]], "history_skill_ids": [1, 2]}
    assert attention_output._sample_token_count(sample) == 6
    with pytest.raises(TypeError, match="expected mapping sample"):
        attention_output._sample_token_count(object())
    with pytest.raises(TypeError, match="scene_abs_values"):
        attention_output._sample_token_count({"scene_abs_values": 1})


def test_sample_token_count_supports_compact_history_bank_samples():
    samples = [{"scene_abs_values": [[0.0]], "history_length": value} for value in (0, 2, 5)]
    assert [attention_output._sample_token_count(sample) for sample in samples] == [2, 6, 12]
    assert max(samples, key=attention_output._sample_token_count)["history_length"] == 5
    assert attention_output._sample_token_count({"scene_abs_values": [[0.0]] * 3, "history_length": 2}) == 8
    sample = {"scene_abs_values": [[0.0]], "history_length": 2, "history_end": 5,
              "_history_markers": tuple({"after_history_length": position} for position in (0, 2, 2, 4))}
    assert attention_output._sample_token_count(sample) == 9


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
    """失效场景和历史 padding 都裁掉，因果 mask、真实权重和 token 顺序保持一致。"""
    roles = torch.tensor([[ROLE_SCENE, ROLE_SCENE, ROLE_STATE, ROLE_SKILL, ROLE_STATE, ROLE_SKILL, ROLE_STATE]])
    padding = torch.tensor([[False, True, False, False, True, True, False]])
    blocked = torch.triu(torch.ones((7, 7), dtype=torch.bool), diagonal=1)
    blocked[6, 0] = True
    weights = torch.arange(98, dtype=torch.float32).reshape(1, 2, 7, 7) / 100
    context = SimpleNamespace(
        dataset=[{"scene_abs_values": [[0.0]] * 2, "history_length": 2}],
        output_dir=tmp_path, device=torch.device("cpu"), encode_batch=lambda batch: batch,
        autocast=nullcontext,
        model=SimpleNamespace(trace=lambda _batch: SimpleNamespace(
            encoded={"role_ids": roles, "padding_mask": padding, "attention_mask": blocked},
            attentions=(weights,),
        )),
    )
    captured = {}
    monkeypatch.setattr(attention_output, "TrainingCollator", lambda: (lambda _samples: {}))
    monkeypatch.setattr(attention_output, "_plot_attention_matrix_grid",
                        lambda values, mask, ids, _path: captured.update(layers=values, mask=mask, roles=ids))
    monkeypatch.setattr(attention_output, "_plot_attention_head_grid",
                        lambda values, _mask, _ids, _path: captured.update(heads=values))
    attention_output.plot_standard_attention_outputs(context, steps=1)
    positions = np.array([0, 2, 3, 6])
    expected = weights[0].numpy()[:, positions, :][:, :, positions]
    np.testing.assert_array_equal(captured["layers"][0], expected)
    np.testing.assert_array_equal(captured["heads"], expected)
    np.testing.assert_array_equal(captured["mask"], blocked.numpy()[np.ix_(positions, positions)])
    np.testing.assert_array_equal(captured["roles"], [ROLE_SCENE, ROLE_STATE, ROLE_SKILL, ROLE_STATE])
