"""按训练缓存 shard 组织 batch 的采样器。"""

from __future__ import annotations

import math
import random
from collections.abc import Iterator, Sequence
from itertools import batched

from ccg_kernels.pytorch.backend import Sampler


class ShardBatchSampler(Sampler[list[int | range]]):
    """按分片打乱自然窗口，跨分片凑齐训练批次；验证仍按原始决策顺序读取。"""

    def __init__(
        self,
        shard_indices: Sequence[Sequence[int | range]],
        *,
        batch_size: int,
        seed: int = 0,
        shuffle: bool = False,
    ):
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if not shard_indices:
            raise ValueError("shard_indices must not be empty")
        self._shard_indices = tuple(indices if isinstance(indices, range) else tuple(indices) for indices in shard_indices)
        if any(not indices for indices in self._shard_indices):
            raise ValueError("shard_indices must not contain empty shards")
        self._batch_size = int(batch_size)
        self._seed = int(seed)
        self._shuffle = bool(shuffle)
        self._iteration = 0
        self._windows = isinstance(self._shard_indices[0][0], range)

    def set_epoch(self, epoch: int) -> None:
        """在续训时按已完成的轮数恢复下一轮的洗牌顺序。"""
        self._iteration = epoch

    def __iter__(self) -> Iterator[list[int | range]]:
        rng = random.Random(self._seed + self._iteration)
        self._iteration += 1
        shard_order = list(range(len(self._shard_indices)))
        if self._shuffle:
            rng.shuffle(shard_order)

        pending = []
        for shard_index in shard_order:
            indices = list(self._shard_indices[shard_index])
            if self._shuffle:
                rng.shuffle(indices)
            if self._windows:
                pending.extend(indices)
            else:
                yield from map(list, batched(indices, self._batch_size))
        if pending:
            yield from map(list, batched(pending, self._batch_size))

    def __len__(self) -> int:
        if self._windows:
            return math.ceil(sum(map(len, self._shard_indices)) / self._batch_size)
        return sum(
            math.ceil(len(indices) / self._batch_size)
            for indices in self._shard_indices
        )


def build_batch_sampler(
    dataset,
    *,
    batch_size: int,
    seed: int,
    shuffle: bool,
    dense_supervision: bool = False,
):
    shard_indices = dataset.compiled_shard_indices()
    if not shard_indices:
        return None
    if dense_supervision:
        shard_indices = tuple(dataset.supervision_windows(shard) for shard in shard_indices)
    return ShardBatchSampler(
        shard_indices,
        batch_size=batch_size,
        seed=seed,
        shuffle=shuffle,
    )
