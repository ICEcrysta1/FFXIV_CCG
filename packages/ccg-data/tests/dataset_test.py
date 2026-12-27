"""训练数据集的缓存读取和样本组装。"""

from __future__ import annotations

from itertools import pairwise

import pytest
from ccg_config.json import write_json
from ccg_contracts.action_space import ActionSpace
from ccg_contracts.game import SkillBook, load_project_config
from ccg_data.cache.compiled_cache import CompiledCacheReader
from ccg_data.collator import TrainingCollator
from ccg_data.dataset import TrainingDataset
from ccg_data.encoding.normalizer import Normalizer
from ccg_fixtures.training_cache import (
    make_dataset,
    make_demo_pt,
    make_illegal_action_pt,
)
from ccg_kernels.pytorch.backend import torch


def test_training_dataset_accepts_single_and_multi_sample_pt_with_same_contract(tmp_path):
    single_pt = make_demo_pt(tmp_path, ["fire_iii"], fight_id="single_demo")
    multi_pt = make_demo_pt(tmp_path, ["fire_iii", "fire_iv"], fight_id="multi_demo")

    dataset = make_dataset([single_pt, multi_pt])

    assert len(dataset) == 3
    assert dataset.skill_feature_names


def test_training_dataset_returns_grouped_sample_and_uses_config_vocab(tmp_path):
    pt_path = make_demo_pt(tmp_path, ["fire_iii", "fire_iv"], fight_id="dataset_demo")

    dataset = make_dataset([pt_path])
    sample = dataset[1]
    fire_iii_vocab_id = dataset.skill_vocab.lookup(
        SkillBook.from_project_config(load_project_config(job_tag="black_mage")).get("fire_iii").game_id
    )

    assert sample["history_length"] == 1
    history_start = sample["history_end"] - sample["history_length"]
    assert sample["history_bank_skill_ids"][history_start].item() == fire_iii_vocab_id
    assert sample["history_bank_skill_features"].shape[1] == len(dataset.skill_feature_names)
    assert "kind" in dataset.skill_feature_names
    kind_index = dataset.skill_feature_names.index("kind")
    assert sample["history_bank_skill_features"][history_start, kind_index].item() == pytest.approx(1.0)
    assert sample["history_bank_skill_potencies"].shape == sample["history_bank_cumulative_dot_potencies"].shape
    assert sample["history_bank_state_abs_values"].shape == sample["history_bank_state_null_mask"].shape
    assert sample["action_values"].shape == (len(sample["action_keys"]),)
    assert sample["current_state_abs_values"].shape == sample["current_state_null_mask"].shape == (dataset.base_state_dim,)
    assert sample["scene_abs_values"].shape[0] == sample["scene_types"].shape[0]
    assert "scene_vectors" not in sample
    assert sample["label_action_key"] == "fire_iv"
    assert "mtp_targets" not in sample


def test_training_dataset_compiles_and_reuses_disk_cache(tmp_path):
    pt_path = make_demo_pt(tmp_path, ["fire_iii", "fire_iv"], fight_id="compiled_cache_demo")
    cache_dir = tmp_path / "cache"

    first = make_dataset([pt_path], cache_dir=cache_dir)
    first_sample = first[1]
    cache_files = list(cache_dir.glob("*.compiled.pt"))

    assert len(cache_files) == 1
    assert isinstance(first._readers[0], CompiledCacheReader)

    second = make_dataset([pt_path], cache_dir=cache_dir)
    second_sample = second[1]

    assert isinstance(second._readers[0], CompiledCacheReader)
    assert second_sample["history_end"] == first_sample["history_end"]
    assert second_sample["history_length"] == first_sample["history_length"]
    assert second_sample["history_bank_skill_ids"].equal(first_sample["history_bank_skill_ids"])
    assert second_sample["current_state_abs_values"].equal(first_sample["current_state_abs_values"])
    assert len(first._shard_cache) == 1

    restored = object.__new__(type(first))
    restored.__setstate__(first.__getstate__())
    assert isinstance(restored._readers[0], CompiledCacheReader)
    assert restored[1]["current_state_abs_values"].equal(first_sample["current_state_abs_values"])


def test_training_dataset_requires_existing_compiled_cache(tmp_path):
    """只读数据集入口必须拒绝缺失缓存，不能回退为在线转换。"""
    source_path = tmp_path / "source.json"
    write_json(source_path, {})

    with pytest.raises(FileNotFoundError, match="compiled cache not found or stale for raw source"):
        TrainingDataset(
            [source_path],
            context_capacity=1024,
            expected_action_space=ActionSpace.from_job_tag("black_mage"),
            normalizer=Normalizer(),
            int_dtype=torch.int32,
            float_dtype=torch.float32,
            cache_dir=tmp_path / "cache",
        )


def test_supervision_windows_reuses_unchanged_shards_and_replans_changed_shards(tmp_path, monkeypatch):
    source = make_demo_pt(tmp_path, ["fire_iii", "fire_iv"], fight_id="window_inventory")
    first = make_dataset([source])
    expected = first.supervision_windows()

    second = object.__new__(TrainingDataset)
    second.__setstate__(first.__getstate__())
    plan = second._supervision_window_ends
    with monkeypatch.context() as patch:
        patch.setattr(second, "_supervision_window_ends", lambda _reader: pytest.fail("重复规划有效窗口"))
        assert second.supervision_windows() == expected
        assert len(second._shard_cache) == 0

    reader, = second._readers
    shard, = reader.shard_paths
    shard.touch()
    planned = []

    def record(reader):
        planned.append(reader)
        return plan(reader)

    monkeypatch.setattr(second, "_supervision_window_ends", record)
    assert second.supervision_windows() == expected
    assert planned == [reader]


def test_training_dataset_history_window_reuses_full_cache(tmp_path):
    pt_path = make_demo_pt(
        tmp_path,
        ["fire_iii", "fire_iv", "fire_iv", "fire_iii"],
        fight_id="history_window_cache_demo",
    )
    cache_dir = tmp_path / "cache"

    short_window = make_dataset([pt_path], cache_dir=cache_dir, max_history=1)
    full_window = make_dataset([pt_path], cache_dir=cache_dir, max_history=2)
    sample_index = next(
        index
        for index in range(len(full_window))
        if int(full_window[index]["history_length"]) >= 2
    )

    assert short_window[sample_index]["history_length"] == 1
    assert full_window[sample_index]["history_length"] == 2
    assert (
        short_window._readers[0].history_bank["skill_ids"].shape
        == full_window._readers[0].history_bank["skill_ids"].shape
    )


def test_training_dataset_cache_loads_shards_lazily_with_global_bound(tmp_path):
    pt_path = make_demo_pt(
        tmp_path,
        ["fire_iii", "fire_iv", "fire_iv"],
        fight_id="lazy_compiled_cache_demo",
    )
    cache_dir = tmp_path / "cache"

    dataset = make_dataset(
        [pt_path],
        cache_dir=cache_dir,
        compiled_cache_shard_size=1,
        compiled_cache_max_shards=1,
    )
    assert len(list(cache_dir.glob("*.shard-*.pt"))) == len(dataset)
    assert len(dataset._shard_cache) == 0

    dataset[0]
    assert len(dataset._shard_cache) == 1
    dataset[1]
    assert len(dataset._shard_cache) == 1
    dataset[0]
    assert len(dataset._shard_cache) == 1


def test_training_dataset_batch_fetch_preserves_requested_order(tmp_path):
    pt_path = make_demo_pt(
        tmp_path,
        ["fire_iii", "fire_iv", "fire_iv"],
        fight_id="batch_fetch_demo",
    )
    dataset = make_dataset(
        [pt_path],
        cache_dir=tmp_path / "cache",
        compiled_cache_shard_size=2,
    )

    # 即使同一分片的场景长度相同，内容变化也必须重新计算窗口终点。
    dataset._readers[0].sample(1)["scene_vectors"].zero_()
    requested = [2, 0, 1, 0]
    batch = dataset.__getitems__(requested)

    assert [sample["metadata"]["step"] for sample in batch] == [
        dataset[index]["metadata"]["step"] for index in requested
    ]
    ends = [sample["_history_budget"]["scene_end_times"] for sample in batch]
    assert ends[0] == ends[1] == ends[3] and ends[0]
    assert ends[2] == ()


def test_training_dataset_treats_raw_skill_id_zero_as_real_ogcd_wait(tmp_path):
    pt_path = make_demo_pt(tmp_path, ["fire_iii"], fight_id="ogcd_wait_demo")

    dataset = make_dataset([pt_path])
    sample = dataset[0]
    ogcd_wait_vocab_id = dataset.skill_vocab.lookup(0)

    assert ogcd_wait_vocab_id > 0
    assert "ogcd_wait" in sample["action_keys"]
    assert dataset.action_to_vocab_id[sample["action_keys"].index("ogcd_wait")] == ogcd_wait_vocab_id


def test_mtp_targets_follow_decisions_across_shards_until_death_or_fight_end(tmp_path):
    first = make_demo_pt(tmp_path, ["fire_iii", "fire_iv", "fire_iv", "fire_iv"], fight_id="first")
    second = make_demo_pt(tmp_path, ["fire_iii"], fight_id="second")
    dataset = make_dataset(
        [first, second], cache_dir=tmp_path / "shards", compiled_cache_shard_size=2, mtp_depth=2,
    )
    reader = dataset._readers[0]
    reader._history_markers = ({
        "token": "<dead/>", "timestamp": 5.0, "step": 4, "after_history_length": reader.sample(3)["history_end"] - 1,
    },)
    fire_iv = dataset.action_keys.index("fire_iv")
    wait = dataset.action_keys.index("ogcd_wait")
    assert dataset[1]["mtp_targets"] == [wait, -100]

    batch = TrainingCollator()(dataset.__getitems__([2, 0, 1, 3, 5, 6, 0]))
    assert batch["mtp_targets"].dtype == torch.long
    assert batch["mtp_targets"].tolist() == [
        [-100, -100], [fire_iv, wait], [wait, -100], [wait, fire_iv],
        [-100, -100], [-100, -100], [fire_iv, wait],
    ]


def test_dense_planning_splits_on_changed_scene_state_and_death(tmp_path):
    path = make_demo_pt(tmp_path, ["fire_iii", "fire_iv", "fire_iv", "fire_iv"], fight_id="boundaries")
    dataset = make_dataset([path], mtp_depth=2)
    reader, = dataset._readers
    shard, = dataset.compiled_shard_indices()
    assert dataset.supervision_windows()[0] == (range(6),)
    reader.sample(1)["scene_vectors"].zero_()
    reader.sample(3)["current_state_skill_state"][0] += 1
    assert dataset._supervision_window_ends(reader) == [1, 2, 4, 6]
    reader._history_markers = ({"token": "<dead/>", "timestamp": 3.0, "step": 4, "after_history_length": 3},)
    windows = tuple(range(start, stop) for start, stop in pairwise((0, *dataset._supervision_window_ends(reader))))
    assert windows == (range(1), range(1, 2), range(2, 3), range(3, 4), range(4, 6))
    batch = TrainingCollator()(dataset.__getitems__(list(windows)))
    assert batch["mtp_targets"].tolist() == [dataset[i]["mtp_targets"] for i in shard]
    assert batch["history_dead_mask"].flatten().tolist() == [False, False, False, True, True]


def test_training_dataset_keeps_current_request_state_for_illegal_output_action(tmp_path):
    pt_path = make_illegal_action_pt(tmp_path)

    dataset = make_dataset([pt_path], normalizer=Normalizer())
    sample = dataset[0]
    fire_iii_index = sample["action_keys"].index("fire_iii")
    null_mask = sample["current_state_null_mask"]
    values = sample["current_state_abs_values"]

    assert bool(sample["action_legal_mask"][fire_iii_index].item()) is False
    assert bool(null_mask.any().item()) is False
    assert torch.isfinite(values).all()


def test_dataset_rejects_action_order_drift_instead_of_reordering(tmp_path, monkeypatch):
    source = make_demo_pt(tmp_path, ["fire_iii"], fight_id="action_order_drift")
    dataset = make_dataset([source])
    reader = dataset._readers[0]
    sample = dict(reader.sample(0), action_keys=list(reversed(dataset.action_keys)))
    monkeypatch.setattr(reader, "sample", lambda _index: sample)
    with pytest.raises(ValueError, match="action output order mismatch"):
        dataset[0]
