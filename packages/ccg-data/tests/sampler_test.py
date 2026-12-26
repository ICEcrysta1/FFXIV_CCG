"""分片内采样、密集窗口合批和训练加载器。"""

from __future__ import annotations

from ccg_contracts.training import RunConfig
from ccg_data.encoding.normalizer import Normalizer
from ccg_data.sampler import WindowBatchSampler, build_batch_sampler
from ccg_fixtures.training_cache import (
    _TEST_TRAINING_PAYLOADS,
    make_demo_pt,
    write_test_compiled_cache,
)
from ccg_kernels.pytorch.precision import load_tensor_dtypes
from ccg_training.bc.dataloaders import build_dataloaders


def test_training_dataloader_uses_shard_batch_sampler_after_precompile(tmp_path):
    first_pt = make_demo_pt(tmp_path, ["fire_iii", "fire_iv"], fight_id="loader_first")
    second_pt = make_demo_pt(tmp_path, ["fire_iii", "fire_iv"], fight_id="loader_second")
    config = RunConfig(
        raw_data_dir=tmp_path,
        output_dir=tmp_path,
        job_tag="black_mage",
        batch_size=1,
        compiled_cache_shard_size=4,
    )
    precision = load_tensor_dtypes()
    cache_dir = tmp_path / "cache"
    for source_path in (first_pt, second_pt):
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

    assert isinstance(train_loader.batch_sampler, WindowBatchSampler)
    assert isinstance(val_loader.batch_sampler, WindowBatchSampler)
    assert all(reader.shard_size == config.compiled_cache_shard_size for reader in train_loader.dataset._readers)
    assert all(reader.shard_size == config.compiled_cache_shard_size for reader in val_loader.dataset._readers)
    training, validation = next(iter(train_loader)), next(iter(val_loader))
    assert training["decision_counts"] == [2]
    assert training["label_index"].shape == (2,)
    assert validation["decision_counts"] == [2]
    assert validation["label_index"].shape == (2,)
    assert validation["decision_rows"].tolist() == [0, 0]


def test_window_batch_sampler_shuffles_sources_and_windows_each_epoch():
    sampler = WindowBatchSampler(
        [[range(i, i + 1) for i in range(start, start + 4)] for start in (0, 4)],
        batch_size=2,
        seed=42,
        shuffle=True,
    )

    first_epoch = list(sampler)
    second_epoch = list(sampler)

    assert len(sampler) == 4
    assert sorted(window.start for batch in first_epoch for window in batch) == list(range(8))
    assert first_epoch != second_epoch
    assert [[window.start for window in batch] for batch in first_epoch] == [[7, 5], [6, 4], [3, 2], [0, 1]]
    assert [[window.start for window in batch] for batch in second_epoch] == [[5, 4], [7, 6], [2, 0], [1, 3]]
    sampler.set_epoch(1)
    assert list(sampler) == second_epoch


def test_dense_sampling_fills_across_shards_and_visits_each_decision_once():
    shards = [(range(3), range(3, 7)), (range(7, 10), range(10, 13))]
    sampler = WindowBatchSampler(shards, batch_size=3, shuffle=True, seed=17)
    batches = list(sampler)
    assert len(sampler) == len(batches) == 2
    assert list(map(len, batches)) == [3, 1]
    indices = [index for batch in batches for window in batch for index in window]
    assert sorted(indices) == list(range(13))
    sampler.set_epoch(0)
    assert list(sampler) == batches


def test_build_batch_sampler_selects_windows():
    class Dataset:
        windows = ()

        def supervision_windows(self):
            return self.windows

    dataset = Dataset()
    assert build_batch_sampler(dataset, batch_size=2, seed=1, shuffle=True) is None
    dataset.windows = ((range(2),),)
    plain = build_batch_sampler(dataset, batch_size=2, seed=1, shuffle=False)
    assert isinstance(plain, WindowBatchSampler)
