"""分片内采样、加权重复和训练加载器。"""

from __future__ import annotations

from ccg_contracts.training import RunConfig
from ccg_data.encoding.normalizer import Normalizer
from ccg_data.sampler import (
    ShardBatchSampler,
    WeightedShardBatchSampler,
    build_batch_sampler,
)
from ccg_fixtures.training_cache import (
    enabled_black_mage_config,
    make_demo_pt,
    write_test_compiled_cache,
)
from ccg_kernels.pytorch.precision import load_tensor_dtypes
from ccg_training.bc.config import load_run_config
from ccg_training.bc.dataloaders import build_dataloaders


def test_training_dataloader_uses_shard_batch_sampler_after_precompile(tmp_path, monkeypatch):
    first_pt = make_demo_pt(tmp_path, ["fire_iii", "fire_iv"], fight_id="loader_first")
    second_pt = make_demo_pt(tmp_path, ["fire_iii", "fire_iv"], fight_id="loader_second")
    config_path = enabled_black_mage_config(tmp_path)
    config = RunConfig(
        raw_data_dir=tmp_path,
        output_dir=tmp_path,
        job_tag="black_mage",
        batch_size=1,
        compiled_cache_shard_size=4,
        oversampling=load_run_config(config_path).oversampling,
    )
    precision = load_tensor_dtypes()
    cache_dir = tmp_path / "cache"
    for source_path in (first_pt, second_pt):
        from ccg_fixtures.training_cache import _TEST_TRAINING_PAYLOADS

        write_test_compiled_cache(
            source_path,
            _TEST_TRAINING_PAYLOADS[source_path.resolve()],
            cache_dir,
            {
                "normalizer": Normalizer(),
                "int_dtype": precision.int_dtype,
                "float_dtype": precision.float_dtype,
                "compiled_cache_shard_size": config.compiled_cache_shard_size,
            },
        )
    train_loader, val_loader, _, _ = build_dataloaders(
        [first_pt],
        config,
        validation_paths=[second_pt],
        int_dtype=precision.int_dtype,
        float_dtype=precision.float_dtype,
        cache_dir=cache_dir,
    )

    assert isinstance(train_loader.batch_sampler, WeightedShardBatchSampler)
    assert isinstance(val_loader.batch_sampler, ShardBatchSampler)
    assert all(reader.shard_size == config.compiled_cache_shard_size for reader in train_loader.dataset._readers)
    assert all(reader.shard_size == config.compiled_cache_shard_size for reader in val_loader.dataset._readers)
    training, validation = next(iter(train_loader)), next(iter(val_loader))
    assert training["decision_counts"] == [2]
    assert training["label_index"].shape == (2,)
    assert validation["label_index"].shape == (1,)
    assert "decision_rows" not in validation


def test_shard_batch_sampler_keeps_batches_local_and_shuffles_each_epoch():
    sampler = ShardBatchSampler(
        [(0, 1, 2, 3), (4, 5, 6, 7)],
        batch_size=2,
        seed=42,
        shuffle=True,
    )

    first_epoch = list(sampler)
    second_epoch = list(sampler)

    assert len(sampler) == 4
    assert sorted(index for batch in first_epoch for index in batch) == list(range(8))
    assert all(len({index // 4 for index in batch}) == 1 for batch in first_epoch)
    assert first_epoch != second_epoch
    assert first_epoch == [[7, 5], [6, 4], [3, 2], [0, 1]]
    assert second_epoch == [[5, 4], [7, 6], [2, 0], [1, 3]]
    sampler.set_epoch(1)
    assert list(sampler) == second_epoch


def test_weighted_shard_batch_sampler_repeats_rare_samples_without_crossing_shards():
    sampler = WeightedShardBatchSampler(
        [(0, 1), (2, 3)],
        (1, 3, 1, 1),
        batch_size=2,
        seed=42,
        shuffle=False,
    )

    batches = list(sampler)

    assert sum(len(batch) for batch in batches) == 6
    assert sum(index == 1 for batch in batches for index in batch) == 3
    assert all(len({0 if index < 2 else 1 for index in batch}) == 1 for batch in batches)


def test_weighted_shard_batch_sampler_preserves_seeded_epoch_order():
    """固定权重和种子时，重复样本的两轮顺序保持不变。"""
    sampler = WeightedShardBatchSampler(
        [(0, 1), (2, 3)],
        (1, 3, 1, 1),
        batch_size=2,
        seed=42,
        shuffle=True,
    )

    assert list(sampler) == [[3, 2], [1, 1], [0, 1]]
    assert list(sampler) == [[2, 3], [0, 1], [1, 1]]


def test_dense_sampling_fills_across_shards_and_repeats_only_requested_decisions():
    shards = [(range(3), range(3, 7)), (range(7, 10),)]
    weights = (1, 2, 2, 1, 1, 3, 1, 1, 1, 1)
    sampler = WeightedShardBatchSampler(shards, weights, batch_size=4, shuffle=True, seed=17)
    batches = list(sampler)
    assert len(sampler) == len(batches) == 2
    assert list(map(len, batches)) == [4, 2]
    indices = [index for batch in batches for window in batch for index in window]
    assert tuple(indices.count(i) for i in range(10)) == weights
    sampler.set_epoch(0)
    assert list(sampler) == batches


def test_build_batch_sampler_selects_by_shards_and_weights():
    class Dataset:
        shards = ()

        def compiled_shard_indices(self):
            return self.shards

    dataset = Dataset()
    assert build_batch_sampler(dataset, batch_size=2, seed=1, shuffle=True) is None
    dataset.shards = ((0, 1),)
    plain = build_batch_sampler(dataset, batch_size=2, seed=1, shuffle=False)
    weighted = build_batch_sampler(dataset, batch_size=2, seed=1, shuffle=True, sample_weights=(1, 2))
    assert isinstance(plain, ShardBatchSampler)
    assert isinstance(weighted, WeightedShardBatchSampler)
