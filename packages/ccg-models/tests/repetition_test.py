"""动作重复惩罚和掩码缓存。"""

import pytest
from ccg_config.repetition import RepetitionConfig
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.execution import move_batch
from ccg_models import repetition as repetition_module


@pytest.mark.parametrize("mode", ("whitelist", "blacklist"))
def test_prepared_repetition_reuses_cached_mask_in_fixed_action_order(mode, monkeypatch):
    config = RepetitionConfig(mode=mode, skills=("b",), penalty=1.25)
    batch = {
        "action_legal_mask": torch.ones((5, 4), dtype=torch.bool),
        "action_keys": [["a", "b", "ogcd_wait", "c"]] * 5,
        "history_action_keys": [["a", "ogcd_wait"], ["a"], [], ["ogcd_wait"], ["b", "ogcd_wait", "ogcd_wait"]],
    }
    prepared = repetition_module.prepare_repetition_penalty(batch, config)
    assert "repetition_penalty_mask" not in batch
    expected = (
        [[True, False, False, False], [True, False, False, False], [False] * 4, [False] * 4, [False] * 4]
        if mode == "whitelist" else
        [[False] * 4, [False] * 4, [False] * 4, [False] * 4, [False, True, False, False]]
    )
    assert prepared["repetition_penalty_mask"].tolist() == expected
    moved = move_batch(prepared, torch.device("cpu"))

    def reject_rebuild(*_args, **_kwargs):
        pytest.fail("forward must reuse the prepared repetition mask")

    monkeypatch.setattr(repetition_module, "_build_repetition_mask_cpu", reject_rebuild)
    for _ in range(2):
        logits = torch.randn(5, 4, requires_grad=True)
        actual = repetition_module.apply_repetition_penalty(logits, moved, config)
        torch.testing.assert_close(actual, logits - torch.tensor(expected) * config.penalty)
        actual.sum().backward()
        assert torch.equal(logits.grad, torch.ones_like(logits))


def test_repetition_cache_is_bounded_and_policy_changes_rebuild_mask():
    first = RepetitionConfig("blacklist", ("a",), 1.0)
    second = RepetitionConfig("blacklist", ("b",), 2.0)
    batch = {"action_legal_mask": torch.ones((1, 2), dtype=torch.bool), "action_keys": [["a", "b"]], "history_action_keys": [["a"]]}
    prepared = repetition_module.prepare_repetition_penalty(batch, first)
    assert not repetition_module.build_repetition_penalty_mask(prepared, second, device="cpu").any()
    assert repetition_module._action_penalty_indices.cache_info().maxsize == 128
    # 调用方修改输入后重新准备，不能复用旧的最近动作快照。
    prepared["history_action_keys"] = [["b"]]
    refreshed = repetition_module.prepare_repetition_penalty(prepared, first)
    assert not refreshed["repetition_penalty_mask"].any()
