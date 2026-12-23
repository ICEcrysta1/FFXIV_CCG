"""多步动作的因果边界、梯度和损失权重。"""

import torch
from ccg_contracts.policy import ModelConfig
from ccg_fixtures.model import make_batch, make_data_spec
from ccg_kernels.causal.encoder import AttentionPrefix, run_causal_encoder
from ccg_kernels.mtp.prediction import MultiTokenPrediction, mtp_loss
from ccg_models.model import CausalPolicyModel
from torch.nn import functional as F


def test_serial_prediction_only_uses_previous_actions_and_valid_history():
    torch.manual_seed(47)
    config = ModelConfig(
        d_model=16, n_layers=1, n_heads=2, ff_dim=24, dropout=0.0, transformer_activation="swiglu",
    )
    spec = make_data_spec(action_to_vocab_id=(3, 2))
    model = CausalPolicyModel(spec, config, vocab_size=4)
    batch = make_batch(spec, batch_size=2)
    batch["history_mask"][0, -1] = False
    main = model(batch)["logits"]
    model.mtp = MultiTokenPrediction(config, depth=2)
    targets = torch.tensor([[1, 0], [0, 1]])
    output = model({**batch, "mtp_targets": targets})
    future = output["mtp_logits"]
    torch.testing.assert_close(output["logits"], main)
    changed = model({**batch, "mtp_targets": torch.tensor([[0, 1], [0, 0]])})
    torch.testing.assert_close(changed["logits"], main)
    torch.testing.assert_close(changed["mtp_logits"][:, 0], future[:, 0])
    torch.testing.assert_close(changed["mtp_logits"][1], future[1])
    assert not torch.allclose(changed["mtp_logits"][0, 1], future[0, 1])

    # 只从第二级反传，第一级、共享嵌入和主干都应该收到梯度。
    F.cross_entropy(future[:, 1], targets[:, 1]).backward()
    first, second = model.mtp.stages
    assert first.projection.weight is not second.projection.weight
    for stage in model.mtp.stages:
        for projection in (stage.projection, stage.block.self_attn.q_proj, stage.block.self_attn.k_proj):
            assert projection.weight.grad.norm() > 0
    assert model.output_head.weight.grad.norm() > 0
    assert model.input_encoder.skill_embed.weight.grad[3].norm() > 0
    assert model.encoder.layers[-1].self_attn.k_proj.weight.grad.norm() > 0

    encoded = model.input_encoder(batch)
    result = run_causal_encoder(model.encoder, encoded, current_only=True, return_prefix=True)
    key, value, valid = result.prefix
    values = value.detach().requires_grad_()
    hidden = model.mtp(
        result.hidden.detach(), torch.randn(2, 2, config.d_model),
        AttentionPrefix(key.detach(), values, valid), model.encoder.rotary_position_encoding,
    )
    grad, = torch.autograd.grad(hidden[0, 1].sum(), values)
    assert grad[0, :, 0].norm() > 0
    assert not grad[0, :, ~valid[0]].count_nonzero()
    assert not grad[1].count_nonzero()
    assert "mtp_logits" not in model.eval()(batch)


def test_mtp_loss_halves_each_depth_and_ignores_unavailable_targets():
    logits = torch.tensor([[[2., 1.], [1., 3.]], [[0., 1.], [2., 2.]]], requires_grad=True)
    targets = torch.tensor([[0, 0], [1, -100]])
    loss = mtp_loss(logits, targets)
    first = F.cross_entropy(logits[:, 0], targets[:, 0])
    second = F.cross_entropy(logits[:1, 1], targets[:1, 1])
    torch.testing.assert_close(0.3 * loss, 0.2 * first + 0.1 * second)
    loss.backward()
    assert not logits.grad[1, 1].count_nonzero()
    empty = mtp_loss(logits, torch.full_like(targets, -100))
    assert empty == 0
    assert not torch.autograd.grad(empty, logits)[0].count_nonzero()
