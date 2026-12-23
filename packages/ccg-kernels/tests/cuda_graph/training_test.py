"""变长训练图在长度和权重变化后的重放回归。"""

import pytest
import torch
from ccg_contracts.policy import ModelConfig
from ccg_fixtures.model import make_data_spec
from ccg_kernels.causal import encoder as causal


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 计算图")
@pytest.mark.parametrize(("width", "return_prefix"), ((64, False), (56, False), (64, True)))
def test_packed_training_graph_replays_with_new_lengths_and_weights(width, return_prefix):
    from ccg_models.model import CausalPolicyModel

    if not torch.cuda.is_bf16_supported() or not torch.backends.cuda.is_flash_attention_available():
        pytest.skip("需要支持 BF16 和 FlashAttention 的显卡")
    torch._dynamo.reset()
    torch.manual_seed(42)
    config = ModelConfig(
        d_model=width, n_heads=4, num_kv_heads=1, n_layers=2, ff_dim=96, dropout=0.0,
        transformer_activation="swiglu", full_attention_residuals=False,
    )
    encoder = CausalPolicyModel(make_data_spec(), config, vocab_size=3).encoder.cuda().train()
    graph = causal.capture_training_graph(encoder, 3, 16, torch.bfloat16, return_prefix=return_prefix)
    seen = []

    def replay(*inputs):
        output = graph(*inputs)
        seen.append(output is not None)
        return output

    # 交替图的执行顺序，随后覆盖满长批次、尾批和超出捕获批量的动态路径。
    for lengths in ([1, 4, 16], [9, 8, 10], [8, 7, 4], [16, 16, 16], [6], [7, 8, 6, 3]):
        tokens = torch.randn(len(lengths), 16, width, device="cuda", requires_grad=True)
        valid = torch.arange(16, device="cuda") < torch.tensor(lengths, device="cuda")[:, None] - 1
        valid[:, -1] = True
        probe = torch.randn_like(tokens[:, -1])
        results = []
        for runner in (replay, None):
            encoded = {"tokens": tokens, "valid": valid}
            if runner is not None:
                encoded["_packed_count"] = sum(lengths)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = causal.run_causal_encoder(
                    encoder, encoded, current_only=True, training_graph=runner, return_prefix=return_prefix,
                )
            loss = (output.hidden * probe).sum()
            if return_prefix:
                prefix = output.prefix
                assert prefix.valid.sum(1).tolist() == lengths
                loss = loss + ((prefix.key + prefix.value).float() * prefix.valid[:, None, :, None]).sum()
            grads = torch.autograd.grad(loss, (tokens, *encoder.parameters()))
            results.append((output.hidden, grads[0], torch.cat([g.flatten() for g in grads[1:]])))
        assert results[0][1][~valid].count_nonzero() == 0
        for actual, expected in zip(*results, strict=True):
            assert (actual - expected).norm() < 0.03 * expected.norm()
        with torch.no_grad():
            encoder.layers[0].linear1.weight.mul_(0.8)
    assert seen == [True, True, True, True, True, False]
