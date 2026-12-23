"""压紧序列的逻辑位置编号。"""

import torch
from ccg_kernels.packing.sequence import build_position_ids


def test_position_ids_are_logical_sequential_when_all_tokens_are_valid():
    position_ids = build_position_ids(prefix_valid=torch.ones((1, 7), dtype=torch.bool))[0].tolist()
    assert position_ids == [0, 1, 2, 3, 4, 5, 6, 7]


def test_position_ids_ignore_right_padding_per_sample():
    position_ids = build_position_ids(prefix_valid=torch.tensor([
        [True] * 4 + [False] * 7,
        [True] * 9 + [False] * 2,
    ]))
    assert position_ids.tolist() == [
        [0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 4],
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 9],
    ]


def test_position_ids_count_valid_tokens_without_right_padding():
    position_ids = build_position_ids(prefix_valid=torch.tensor([
        [False, True, True, False, False, True, True, False, False, True, True],
    ]))
    assert position_ids.tolist() == [[0, 0, 1, 0, 0, 2, 3, 0, 0, 4, 5, 6]]
