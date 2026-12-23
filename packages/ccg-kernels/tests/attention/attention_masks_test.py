from __future__ import annotations

import pytest
from ccg_kernels.attention.attention_masks import build_causal_attention_mask
from ccg_kernels.pytorch.backend import torch


def test_attention_rejects_negative_token_lengths():
    with pytest.raises(ValueError, match="non-negative"):
        build_causal_attention_mask(
            token_count=-1,
            device=torch.device("cpu"),
        )
