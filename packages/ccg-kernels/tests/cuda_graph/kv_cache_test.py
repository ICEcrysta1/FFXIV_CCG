"""自回归回放的 CUDA 后缀图复用回归。"""

from copy import deepcopy

import pytest
import torch
from ccg_fixtures.model import make_kv_batch, make_kv_model
from ccg_kernels.cuda_graph.kv_cache import SuffixGraph
from ccg_kernels.kv_cache.prefix import KVCacheSlot, TransformerKVCache


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 计算图")
@torch.inference_mode()
def test_suffix_graph_replays_after_row_exit_and_reanchor(monkeypatch):
    torch.manual_seed(421)
    full = make_kv_model(activation="swiglu").cuda()
    cached = deepcopy(full)
    cache = None
    replays = []
    replay = SuffixGraph.replay

    def record(graph, tokens, *args):
        replays.append((graph, tokens.shape[0]))
        return replay(graph, tokens, *args)

    monkeypatch.setattr(SuffixGraph, "replay", record)
    for step, (rows, length) in enumerate(((2, 0), (2, 1), (2, 2), (1, 3), (1, 1), (1, 2))):
        if step == 3:
            cache = TransformerKVCache.from_slots([KVCacheSlot(cache, row=1)])
        batch = make_kv_batch(length, current_state_offset=float(step))
        # 单分量输入避免批量变化引入投影舍入误差，重锚时替换首个场景。
        batch["history_state_vectors"].zero_()
        batch["history_skill_features"].zero_()
        batch["scene_vectors"].zero_()
        batch["scene_vectors"][:, 0, 0] = float(step >= 4)
        batch = {key: value.repeat_interleave(rows, dim=0).cuda() for key, value in batch.items()}
        if rows == 2:
            batch["scene_mask"][0, 1] = False
        result = cached(batch, kv_cache=cache)
        cache = result["kv_cache"]
        torch.testing.assert_close(result["logits"], full(batch)["logits"], rtol=1e-4, atol=2e-5)

    assert [rows for _, rows in replays] == [2, 2, 1, 1]
    assert all(graph is replays[0][0] for graph, _ in replays)
