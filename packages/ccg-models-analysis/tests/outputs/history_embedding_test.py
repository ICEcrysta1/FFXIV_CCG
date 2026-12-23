"""验证历史向量选取、归一化和空历史绘图。"""

from __future__ import annotations

import numpy as np
from ccg_kernels.pytorch.backend import torch
from ccg_models_analysis.outputs import history_embedding as history_output


def test_history_embedding_views_exclude_padding_and_support_empty_history(
    monkeypatch, tmp_path, make_analysis_context, make_history_input_encoding,
):
    context = make_analysis_context(tmp_path)
    context.output_dir.mkdir(parents=True)
    class Encoder:
        def __call__(self, batch):
            values = torch.tensor([[[1.0, 2.0], [float("nan"), float("nan")]]])
            return make_history_input_encoding(values, values + 3.0, batch['history_mask'])
    context.model.input_encoder = Encoder()
    monkeypatch.setattr(history_output, "skill_name_by_vocab_id", lambda _context: {1: "fire"})
    values = {
        "history_skill_ids": torch.tensor([[1, 0]]),
        "history_mask": torch.tensor([[True, False]]),
    }
    monkeypatch.setattr("ccg_models_analysis.context.TrainingCollator", lambda: (lambda _samples: values))
    assert all(path.is_file() for path in history_output.plot_history_embeddings(context, batch_size=1))
    values["history_mask"] = torch.zeros((1, 2), dtype=torch.bool)
    assert all(path.is_file() for path in history_output.plot_history_embeddings(context, batch_size=1))


def test_history_pca_uses_actual_normalized_input_encoder_output(
    monkeypatch, tmp_path, make_analysis_context,
):
    """用真实编码器核对 post-role 输入，不在分析或测试中复制 RMS 公式。"""
    from ccg_config.policy import ModelConfig

    from common.policy.model.layers.input_encoder import CausalInputEncoder
    from tests.training._causal_fixtures import make_batch, make_data_spec

    torch.manual_seed(81)
    encoder = CausalInputEncoder(
        make_data_spec(), ModelConfig(d_model=8, n_layers=1, n_heads=2, ff_dim=16), vocab_size=3)
    batch = make_batch(batch_size=2, scene_length=2, history_length=2)
    batch['history_skill_ids'] = torch.tensor([[1, 0], [2, 1]])
    batch['history_mask'] = torch.tensor([[True, False], [True, True]])
    batch['scene_mask'] = torch.tensor([[False, True], [True, True]])
    batch['history_state_vectors'] = torch.cat((
        torch.randn(2, 2, encoder.data_spec.base_state_dim),
        torch.randint(0, 2, (2, 2, encoder.data_spec.state_dim - encoder.data_spec.base_state_dim)).float(),
    ), dim=-1)
    batch['history_skill_features'] = torch.randn(2, 2, 2)
    batch['current_state_vectors'] = torch.cat((
        torch.randn(2, encoder.data_spec.base_state_dim),
        torch.randint(0, 2, (2, encoder.data_spec.state_dim - encoder.data_spec.base_state_dim)).float(),
    ), dim=-1)
    context = make_analysis_context(tmp_path)
    context.output_dir.mkdir(parents=True)
    context.model.input_encoder = encoder
    monkeypatch.setattr("ccg_models_analysis.context.TrainingCollator", lambda: (lambda _samples: batch))
    monkeypatch.setattr(history_output, 'skill_name_by_vocab_id', lambda _context: {1: 'fire', 2: 'ice'})
    returned = []
    handle = encoder.register_forward_hook(lambda _module, _args, output: returned.append(output))
    fitted = []
    original = history_output.pca_projection

    def record(values, components):
        fitted.append(values.copy())
        return original(values, components)

    monkeypatch.setattr(history_output, 'pca_projection', record)
    try:
        paths = history_output.plot_history_embeddings(context, batch_size=2)
    finally:
        handle.remove()
    assert all(path.is_file() for path in paths)
    assert len(returned) == 1 and len(fitted) == 2
    encoded = returned[0]
    for actual, kind in zip(fitted, ('skill', 'state')):
        positions = encoded[f'history_{kind}_positions']
        expected = encoded['tokens'].gather(1, positions.unsqueeze(-1).expand(-1, -1, 8))
        np.testing.assert_array_equal(actual, expected[batch['history_mask']].numpy())
        np.testing.assert_allclose(np.sqrt(np.mean(actual ** 2, axis=1)), 1.0, atol=2e-5, rtol=0)
