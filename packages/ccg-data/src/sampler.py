"""按战斗分组、按监督窗口合批。"""

from __future__ import annotations

import math
import random
from collections.abc import Iterator, Sequence
from itertools import batched

from ccg_kernels.pytorch.backend import Sampler


class WindowBatchSampler(Sampler[list[range]]):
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
            raise ValueError("groups must not be empty")
        self._groups = tuple(tuple(indices) for indices in groups)
        if any(not indices for indices in self._groups):
            raise ValueError("groups must not contain empty groups")
        self._batch_size = int(batch_size)
        self._seed = int(seed)
        self._iteration = 0

    def set_epoch(self, epoch: int) -> None:
        """在续训时按已完成的轮数恢复下一轮的洗牌顺序。"""
        self._iteration = epoch

    def __iter__(self) -> Iterator[list[range]]:
        rng = random.Random(self._seed + self._iteration)
        self._iteration += 1
        groups = list(self._groups)
        rng.shuffle(groups)

        def windows():
            for group in groups:
                shuffled = list(group)
                rng.shuffle(shuffled)
                yield from shuffled

        yield from map(list, batched(windows(), self._batch_size))

    def __len__(self) -> int:
        return math.ceil(sum(map(len, self._groups)) / self._batch_size)


def build_batch_sampler(
    dataset,
    *,
    batch_size: int,
    seed: int,
):
    groups = dataset.supervision_windows()
    if not groups:
        return None
    return WindowBatchSampler(
        groups,
        batch_size=batch_size,
        seed=seed,
    )
