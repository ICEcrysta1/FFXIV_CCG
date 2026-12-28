"""按战斗分组、按监督窗口合批。"""

from __future__ import annotations

import math
import random
from collections.abc import Iterator, Sequence
from itertools import batched
from typing import NamedTuple

from ccg_kernels.pytorch.backend import Sampler


class TrainingWindow(NamedTuple):
    indices: range
    crop_seed: int


class WindowBatchSampler(Sampler[list[TrainingWindow]]):
    """按整场和场内窗口洗牌，跨分片凑齐训练批次。"""

    def __init__(
        self,
        groups: Sequence[Sequence[range]],
        *,
        batch_size: int,
        seed: int = 0,
    ):
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if not groups:
            raise ValueError("training dataset has no supervision windows")
        self._groups = tuple(tuple(indices) for indices in groups)
        if any(not indices for indices in self._groups):
            raise ValueError("groups must not contain empty groups")
        self._batch_size = int(batch_size)
        self._seed = int(seed)
        self._iteration = 0

    def set_epoch(self, epoch: int) -> None:
        """在续训时按已完成的轮数恢复下一轮的洗牌顺序。"""
        self._iteration = epoch

    def __iter__(self) -> Iterator[list[TrainingWindow]]:
        epoch_seed = self._seed + self._iteration
        rng = random.Random(epoch_seed)
        # 裁剪和洗牌独立，续训只需恢复轮次。
        crop_rng = random.Random(f"history:{epoch_seed}")
        self._iteration += 1
        groups = list(self._groups)
        rng.shuffle(groups)

        def windows():
            for group in groups:
                shuffled = list(group)
                rng.shuffle(shuffled)
                yield from shuffled

        for batch in batched(windows(), self._batch_size):
            crop_seed = crop_rng.getrandbits(64)
            yield [TrainingWindow(window, crop_seed) for window in batch]

    def __len__(self) -> int:
        return math.ceil(sum(map(len, self._groups)) / self._batch_size)
