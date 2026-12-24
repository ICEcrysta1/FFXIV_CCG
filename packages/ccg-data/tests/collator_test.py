"""训练合批的历史裁剪、填充与监督字段。"""

from __future__ import annotations

import random
from copy import deepcopy

import pytest
from ccg_contracts.policy import ModelConfig
from ccg_contracts.repetition import RepetitionConfig
from ccg_data.collator import TrainingCollator
from ccg_data.encoding.context_encoding import ContextEncoder
from ccg_data.sampler import build_batch_sampler
from ccg_fixtures.model import (
    make_batch,
    make_data_spec,
    make_input_contract,
)
from ccg_fixtures.training_cache import make_dataset, make_demo_pt
from ccg_kernels.normalization.state import raw_state_delta
from ccg_kernels.pytorch.backend import torch
from ccg_models import repetition as repetition_module


def test_dense_windows_match_single_decisions_including_resets_and_future_labels(tmp_path):
    path = make_demo_pt(tmp_path, ["fire_iii", "fire_iv", "fire_iv", "fire_iv"], fight_id="dense")
    dataset = make_dataset([path], context_capacity=8, history_reset_keep=1, mtp_depth=2)
    sampler = build_batch_sampler(dataset, batch_size=32, seed=7, shuffle=False, dense_supervision=True)
    windows, = sampler
    assert [index for window in windows for index in window] == list(range(len(dataset)))
    assert 1 < len(windows) < len(dataset)
    collator = TrainingCollator(plan_packing=True)
    dense = collator(dataset.__getitems__(windows))
    plain = collator(dataset.__getitems__(list(range(len(dataset)))))
    for field in ("label_index", "action_values", "action_legal_mask", "quality_label_levels", "mtp_targets"):
        assert dense[field].equal(plain[field])
    assert dense["metadata"] == plain["metadata"]
    assert dense["decision_counts"] == list(map(len, windows))
    assert dense["_decision_width"] == max(map(len, windows))
    assert dense["_packed_count"] < plain["_packed_count"]
    encoder = ContextEncoder(dataset.normalizer, dataset.schema, layout=dataset.state_layout)
    batch, reference = encoder.encode(dense), encoder.encode(plain)
    for idx, (row, column, offset) in enumerate(zip(
        batch["decision_rows"], batch["decision_columns"], batch["decision_offsets"], strict=True,
    )):
        assert windows[row][column] == idx
        assert offset == 2 * (windows[row].stop - 1 - idx)
        assert batch["scene_vectors"][row, batch["scene_mask"][row]].equal(
            reference["scene_vectors"][idx, reference["scene_mask"][idx]],
        )
        length = int(plain["history_lengths"][idx])
        for name in ("state_vectors", "state_null_mask", "state_reset_mask"):
            value = batch[f"history_{name}"][row, length] if offset else batch[f"current_{name}"][row]
            assert value.equal(reference[f"current_{name}"][idx])


def test_dense_crop_keeps_the_supervised_suffix_across_shards(tmp_path):
    path = make_demo_pt(tmp_path, ["fire_iii", "fire_iv", "fire_iv", "fire_iv"], fight_id="dense_crop")
    dataset = make_dataset([path], cache_dir=tmp_path / "shards", compiled_cache_shard_size=3, mtp_depth=2)
    sampler = build_batch_sampler(dataset, batch_size=2, seed=7, shuffle=False, dense_supervision=True)
    windows, = sampler
    assert windows == [range(3), range(3, 6)]
    collator = TrainingCollator(history_truncation_enabled=True, history_truncation_probability=1.0,
                                history_min_recent=2)
    batch = collator(dataset.__getitems__(windows))
    assert batch["history_lengths"].tolist() == [2, 4]
    keys = dataset[5]["history_bank_action_keys"]
    assert batch["history_action_keys"] == [list(keys[1:3]), list(keys[2:6])]
    assert batch["decision_offsets"].tolist() == [4, 2, 0] * 2
    assert batch["mtp_targets"].tolist() == [dataset[i]["mtp_targets"] for i in range(6)]


def test_compact_collator_deduplicates_copied_bank_by_explicit_id(tmp_path):
    pt_path = make_demo_pt(tmp_path, ["fire_iii", "fire_iv"], fight_id="bank_id_demo")
    dataset = make_dataset([pt_path])
    original = dataset[1]
    copied = dict(original)
    for key in (
        "history_bank_skill_ids",
        "history_bank_skill_features",
        "history_bank_state_abs_values",
        "history_bank_state_null_mask",
    ):
        copied[key] = copied[key].clone()

    batch = TrainingCollator()([original, copied])

    assert batch["history_bank_skill_ids"].shape[0] == original["history_bank_skill_ids"].shape[0]
    assert batch["history_ends"].tolist() == [original["history_end"], original["history_end"]]


def test_training_collator_pads_history_and_scene_lengths(tmp_path):
    short_pt = make_demo_pt(tmp_path, ["fire_iii"], fight_id="short_demo")
    long_pt = make_demo_pt(
        tmp_path,
        ["fire_iii", "fire_iv", "fire_iv"],
        fight_id="long_demo",
    )

    short_dataset = make_dataset([short_pt])
    long_dataset = make_dataset([long_pt])
    collator = TrainingCollator()
    batch = collator([short_dataset[0], long_dataset[2]])

    assert "history_skill_ids" not in batch
    assert batch["history_lengths"].tolist() == [0, 2]
    assert batch["history_mask"].shape == (2, 2)
    assert batch["history_mask"][0].sum().item() == 0
    assert batch["history_mask"][1].sum().item() == 2
    assert batch["scene_abs_values"].ndim == 3
    assert batch["scene_mask"].shape[:2] == batch["scene_abs_values"].shape[:2]
    assert batch["current_state_abs_values"].shape == batch["current_state_null_mask"].shape == (2, short_dataset.base_state_dim)


@pytest.mark.parametrize("levels, status, percentile, error", [
    ([0], "attributed_label", 50.0, "levels"),
    ([4], "attributed_label", 50.0, "levels"),
    ([3], "unannotated", 50.0, "available annotation"),
    ([3], "attributed_label", None, "percentile"),
    ([3], "attributed_label", -1.0, "percentile"),
    ([3], "attributed_label", 101.0, "percentile"),
    ([3], "attributed_label", float("nan"), "percentile"),
    ([3], "attributed_label", float("inf"), "percentile"),
    ([3], "attributed_label", -float("inf"), "percentile"),
])
def test_training_collator_rejects_invalid_quality_supervision_on_cpu(
    tmp_path, levels, status, percentile, error,
):
    pt_path = make_demo_pt(tmp_path, ["fire_iii"], fight_id="invalid_quality")
    sample = make_dataset([pt_path])[0]
    sample = {
        **sample,
        "quality_label_levels": torch.tensor(levels, dtype=torch.int32),
        "metadata": {
            **sample["metadata"], "quality_label_status": status, "percentile": percentile,
        },
    }
    with pytest.raises(ValueError, match=error):
        TrainingCollator(require_quality_percentile=True)([sample])


@pytest.mark.parametrize("collator_options", [{}, {"require_quality_percentile": False}])
def test_unweighted_dataloader_accepts_tagged_sample_without_percentile(
    tmp_path, collator_options,
):
    from ccg_training.bc.loss import compose_training_loss

    pt_path = make_demo_pt(tmp_path, ["fire_iii"], fight_id="legacy_tagged_quality")
    sample = make_dataset([pt_path])[0]
    sample = {
        **sample,
        "quality_label_levels": torch.tensor([3], dtype=torch.int32),
        "metadata": {
            **sample["metadata"], "quality_label_status": "attributed_label", "percentile": None,
        },
    }
    loader = torch.utils.data.DataLoader(
        [sample], batch_size=1, collate_fn=TrainingCollator(**collator_options),
    )
    batch = next(iter(loader))
    assert batch["quality_label_levels"].tolist() == [[3]]
    assert batch["quality_annotation_available"].tolist() == [True]
    assert batch["source_quality"].tolist() == [-1.0]
    logits = torch.zeros_like(batch["action_legal_mask"], dtype=torch.float32)
    loss = compose_training_loss({"logits": logits}, batch)
    expected = torch.nn.functional.cross_entropy(logits, batch["label_index"])
    torch.testing.assert_close(loss.primary, expected)


@pytest.mark.parametrize("levels, status, error", [
    ([0], "attributed_label", "levels"),
    ([4], "attributed_label", "levels"),
    ([3], "unannotated", "available annotation"),
])
def test_unweighted_collator_still_rejects_invalid_quality_labels(tmp_path, levels, status, error):
    pt_path = make_demo_pt(tmp_path, ["fire_iii"], fight_id="invalid_unweighted_quality")
    sample = make_dataset([pt_path])[0]
    sample = {
        **sample,
        "quality_label_levels": torch.tensor(levels, dtype=torch.int32),
        "metadata": {
            **sample["metadata"], "quality_label_status": status, "percentile": None,
        },
    }
    with pytest.raises(ValueError, match=error):
        TrainingCollator(require_quality_percentile=False)([sample])


def test_training_collator_allows_unknown_percentile_for_untagged_samples(tmp_path):
    pt_path = make_demo_pt(tmp_path, ["fire_iii"], fight_id="unknown_quality")
    sample = make_dataset([pt_path])[0]
    samples = [
        {
            **sample,
            "quality_label_levels": torch.empty(0, dtype=torch.int32),
            "metadata": {**sample["metadata"], "percentile": percentile},
        }
        for percentile in (None, float("nan"))
    ]
    batch = TrainingCollator(require_quality_percentile=True)(samples)
    assert batch["quality_label_levels"].shape == (2, 0)
    assert batch["source_quality"][0].item() == -1.0
    assert torch.isnan(batch["source_quality"][1])


@pytest.mark.parametrize("source_device, default_device", [
    ("cpu", "cpu"), ("cuda", "cpu"), ("cpu", "cuda"),
])
@pytest.mark.parametrize("int_dtype_name", ["int16", "int32"])
def test_quality_padding_preserves_cast_broadcast_and_device(
    source_device, default_device, int_dtype_name,
):
    """padding 保留逐行转换，不能由首行 dtype 截断后续标签，也不改变广播输入。"""
    from ccg_data.collator import _collate_quality_supervision

    if "cuda" in (source_device, default_device) and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    samples = [
        {"quality_label_levels": torch.tensor(value, dtype=dtype, device=source_device), "metadata": {}}
        for value, dtype in (
            ([1], torch.int8), ([257, 3], torch.int64),
            (2, torch.int32), ([[[1, 3]]], torch.int32), ([], torch.int64),
        )
    ]
    samples.append({"metadata": {}})
    int_dtype = getattr(torch, int_dtype_name)
    with torch.device(default_device):
        batch = _collate_quality_supervision(
            samples, int_dtype=int_dtype, float_dtype=torch.float32,
        )

    assert batch["quality_label_levels"].tolist() == [[1, 0], [257, 3], [2, 0], [1, 3], [0, 0], [0, 0]]
    assert batch["quality_label_levels"].dtype == int_dtype
    assert batch["quality_label_mask"].tolist() == [
        [True, False], [True, True], [True, False], [True, True], [False, False], [False, False],
    ]
    assert batch["quality_label_mask"].dtype == torch.bool
    assert all(value.device.type == default_device for value in batch.values())


@pytest.mark.parametrize("shape", [(2, 1), (0, 2), (2, 0), (1, 2, 1), (0, 1, 0)])
def test_quality_padding_rejects_shapes_that_cannot_broadcast_to_one_row(shape):
    """不能通过 flatten 意外接受原先切片赋值拒绝的标签矩阵。"""
    from ccg_data.collator import _collate_quality_supervision

    samples = [{"quality_label_levels": torch.ones(shape, dtype=torch.int32), "metadata": {}}]
    with pytest.raises(RuntimeError, match="expand"):
        _collate_quality_supervision(
            samples, int_dtype=torch.int32, float_dtype=torch.float32,
        )


def test_quality_padding_preserves_all_empty_and_missing_labels():
    from ccg_data.collator import _collate_quality_supervision

    batch = _collate_quality_supervision(
        [{"quality_label_levels": torch.empty((1, 0), dtype=torch.int64), "metadata": {}},
         {"metadata": {}}],
        int_dtype=torch.int32, float_dtype=torch.float32,
    )
    assert batch["quality_label_levels"].shape == batch["quality_label_mask"].shape == (2, 0)
    assert batch["quality_label_levels"].dtype == torch.int32
    assert batch["quality_label_mask"].dtype == torch.bool


def test_random_history_crop_also_rechecks_budget_without_mutating_the_source():
    from ccg_data.collator import TrainingCollator

    sample = {
        "history_length": 2, "history_end": 3,
        "_history_budget": {
            "context_capacity": 9, "total_history": 2,
            "request_times": (0.1, 0.0), "scene_end_times": (0.05,) * 7,
            "current_request_time": 0.2,
        },
    }
    collator = TrainingCollator(history_truncation_enabled=True, history_truncation_probability=1.0)
    assert collator._truncate_early_history(sample)["history_length"] == 0
    assert sample["history_length"] == 2


def _sample(history_length, scene_length):
    spec = make_data_spec(base_state_dim=3, scene_dim=3)
    values = make_batch(spec, history_length=history_length, scene_length=scene_length)
    sample = {key: value[0] for key, value in values.items()}
    sample.update(metadata={}, label_action_key=spec.action_keys[0], label_index=0)
    sample["action_keys"] = list(spec.action_keys)
    sample["history_action_keys"] = [spec.action_keys[0]] * history_length
    sample["action_values"] = torch.ones(spec.num_actions)
    states = torch.arange(history_length * 3, dtype=torch.float32).reshape(history_length, 3)
    nulls = torch.zeros_like(states, dtype=torch.bool)
    deltas, resets = raw_state_delta(states, nulls)
    if history_length > 1:
        deltas[1:], resets[1:] = raw_state_delta(states[1:], nulls[1:], states[:-1], nulls[:-1])
    sample = {key: value for key, value in sample.items() if not key.startswith("history_")}
    for name, value in (
        ("skill_ids", torch.arange(1, history_length + 1, dtype=torch.int32)),
        ("skill_features", torch.zeros(history_length, spec.skill_feature_dim)),
        ("state_abs_values", states), ("state_delta_values", deltas),
        ("state_null_mask", nulls), ("state_delta_reset_mask", resets),
        ("state_skill_state", torch.zeros((history_length, spec.state_dim - spec.base_state_dim), dtype=torch.float32)),
    ):
        sample["history_bank_" + name] = torch.cat((value.new_zeros((1, *value.shape[1:])), value))
    sample.update(history_length=history_length, history_end=history_length + 1,
                  history_bank_id=str(id(sample)),
                  history_bank_action_keys=("", *([spec.action_keys[0]] * history_length)))
    combined = sample.pop("current_state_vectors")
    sample["current_state_abs_values"] = combined[:spec.base_state_dim]
    sample["current_state_skill_state"] = combined[spec.base_state_dim:]
    sample.pop("current_state_reset_mask")
    sample["current_state_delta_values"] = torch.zeros(spec.base_state_dim)
    sample["current_state_delta_reset_mask"] = torch.zeros(spec.base_state_dim, dtype=torch.bool)
    sample["_history_budget"] = {
        "context_capacity": ModelConfig.context_capacity,
        "total_history": history_length,
        "request_times": tuple(states[:, 0].tolist()),
        "scene_end_times": (200.0,) * scene_length,
        "current_request_time": float(sample["current_state_abs_values"][0]),
    }
    sample.pop("scene_vectors")
    sample["scene_abs_values"] = torch.tensor([0.0, 200.0, 200.0]).expand(scene_length, -1).clone()
    return sample


@pytest.mark.parametrize("lengths", (((0, 0), (0, 0)), ((1, 2), (3, 0)), ((2, 1), (2, 1))))
def test_native_padding_preserves_values_dtypes_empty_shapes_and_null_mask(lengths):
    samples = [_sample(*length) for length in lengths]
    originals = deepcopy(samples)
    contract = make_input_contract(make_data_spec(base_state_dim=3, scene_dim=3))
    encoder = ContextEncoder(contract.create_normalizer(), contract.schema, layout=contract.schema.state_layout(tuple(contract.data_spec["action_keys"])))
    expected = [encoder.encode(TrainingCollator()([sample])) for sample in samples]
    prepared = TrainingCollator(plan_packing=True)(samples)
    batch = encoder.encode(prepared)
    assert prepared["_scene_width"] == batch["scene_mask"].shape[1]
    assert prepared["_packed_count"] == int(
        batch["scene_mask"].sum() + 2 * batch["history_mask"].sum() + batch["history_dead_mask"].sum()
    ) + len(samples)
    for kind, key in (("history", "history_skill_ids"), ("scene", "scene_vectors")):
        sizes = [sample[key].shape[1] for sample in expected]
        expected_mask = [[index < length for index in range(max(sizes))] for length in sizes]
        assert batch[f"{kind}_mask"].tolist() == expected_mask
    for key, pad_value in (("history_skill_ids", 0), ("history_skill_features", 0), ("history_state_vectors", 0), ("history_state_null_mask", True), ("scene_vectors", 0), ("scene_types", 0)):
        assert batch[key].dtype == expected[0][key].dtype
        for index, sample in enumerate(expected):
            length = sample[key].shape[1]
            torch.testing.assert_close(batch[key][index, :length], sample[key][0])
            assert (batch[key][index, length:] == pad_value).all()
    for index, sample in enumerate(samples):
        for key, value in sample.items():
            if isinstance(value, torch.Tensor):
                assert torch.equal(value, originals[index][key])


def test_compact_padding_mask_and_history_truncation_stay_aligned():
    sample = _sample(3, 0)
    compact = dict(sample, history_bank_action_keys=("", "a", "b", "ogcd_wait"))

    class KeepTwo:
        def random(self):
            return 0.0

        def randint(self, _start, _end):
            return 2

    collator = TrainingCollator(
        history_truncation_enabled=True, history_truncation_probability=1.0, rng=KeepTwo(), plan_packing=True,
    )
    batch = collator([compact, dict(compact, history_end=0, history_length=0)])
    assert batch["_packed_count"] == 6
    assert batch["history_lengths"].tolist() == [2, 0]
    assert batch["history_mask"].tolist() == [[True, True], [False, False]]
    assert batch["history_action_keys"] == [["b", "ogcd_wait"], []]
    assert batch["history_bank_skill_ids"].data_ptr() == compact["history_bank_skill_ids"].data_ptr()


def test_repetition_preparation_follows_history_truncation_in_fixed_action_space():
    class Augmentation:
        def random(self):
            return 0.0

        def randint(self, _start, _end):
            return 2

    sample = _sample(3, 0)
    sample["history_bank_action_keys"] = ("", "a", "b", "ogcd_wait")
    sample["action_keys"] = ["a", "b", "ogcd_wait"]
    sample["label_action_key"] = "a"
    sample["action_values"] = torch.ones(3)
    sample["action_legal_mask"] = torch.ones(3, dtype=torch.bool)
    collator = TrainingCollator(
        history_truncation_enabled=True, history_truncation_probability=1.0,
        rng=Augmentation(),
    )
    config = RepetitionConfig("blacklist", ("b",), 1.0)
    prepared = repetition_module.prepare_repetition_penalty(collator([sample]), config)
    assert prepared["history_action_keys"] == [["b", "ogcd_wait"]]
    assert prepared["action_keys"] == [["a", "b", "ogcd_wait"]]
    assert prepared["repetition_penalty_mask"].tolist() == [[False, True, False]]


def test_training_collator_requires_current_state_action_values(tmp_path):
    pt_path = make_demo_pt(tmp_path, ["fire_iii", "fire_iv"], fight_id="value_batch_demo")
    dataset = make_dataset([pt_path])
    sample = dict(dataset[0])
    assert "value" not in dataset.skill_feature_names
    sample.pop("action_values")
    with pytest.raises(KeyError, match="action_values"):
        TrainingCollator()([sample])


def test_training_collator_preserves_dynamic_action_values_from_state(tmp_path):
    pt_path = make_demo_pt(tmp_path, ["fire_iii", "fire_iv"], fight_id="dynamic_value_batch_demo")
    sample = dict(make_dataset([pt_path])[0])
    runtime_values = torch.arange(len(sample["action_keys"]), dtype=sample["action_values"].dtype)
    sample["action_values"] = runtime_values
    batch = TrainingCollator()([sample])
    torch.testing.assert_close(batch["action_values"][0], runtime_values)


def test_training_collator_truncates_only_early_history_and_preserves_scene(tmp_path):
    pt_path = make_demo_pt(tmp_path, ["fire_iii", "fire_iv"], fight_id="history_demo")
    dataset = make_dataset([pt_path])
    sample = dict(dataset[1])
    state_width = sample["history_bank_state_abs_values"].shape[-1]
    feature_width = sample["history_bank_skill_features"].shape[-1]
    sample["history_action_keys"] = ["old", "middle", "latest"]
    sample["history_end"] = 4
    sample["history_length"] = 3
    sample["history_bank_action_keys"] = ("", "old", "middle", "latest")
    sample["history_bank_skill_ids"] = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    sample["history_bank_skill_features"] = torch.zeros((4, feature_width))
    sample["history_bank_state_abs_values"] = torch.zeros((4, state_width))
    sample["history_bank_state_abs_values"][:, 0] = torch.tensor([0.0, 10.0, 20.0, 30.0])
    sample["history_bank_state_null_mask"] = torch.zeros((4, state_width), dtype=torch.bool)
    sample["history_bank_state_delta_values"] = torch.zeros((4, state_width))
    sample["history_bank_state_delta_reset_mask"] = torch.zeros((4, state_width), dtype=torch.bool)
    request_time_index = dataset.state_layout.request_time_index
    sample["_history_budget"] = {
        **sample["_history_budget"],
        "total_history": 3,
        "request_times": tuple(sample["history_bank_state_abs_values"][1:, request_time_index].tolist()),
    }
    scene_before = sample["scene_abs_values"].clone()
    decision_before = {
        key: sample[key].clone()
        for key in (
            "current_state_abs_values",
            "current_state_null_mask",
            "action_values",
            "action_legal_mask",
        )
    }

    batch = TrainingCollator(
        history_truncation_enabled=True,
        history_truncation_probability=1.0,
        history_min_recent=1,
        rng=random.Random(0),
    )([sample])

    history_length = int(batch["history_lengths"][0].item())
    assert 1 <= history_length < 3
    assert batch["history_action_keys"][0][-1] == "latest"
    assert batch["history_bank_state_abs_values"][batch["history_ends"][0] - 1, 0].item() == 30.0
    assert torch.equal(batch["scene_abs_values"][0, : scene_before.shape[0]], scene_before)
    for key, expected in decision_before.items():
        assert torch.equal(batch[key][0], expected)


def test_training_collator_preserves_fixed_output_order_and_label_mapping(tmp_path):
    pt_path = make_demo_pt(tmp_path, ["fire_iii", "fire_iv"], fight_id="fixed_action_demo")
    dataset = make_dataset([pt_path])
    samples = [dataset[1], dataset[0]]
    batch = TrainingCollator(rng=random.Random(0))(samples)
    for index, sample in enumerate(samples):
        assert tuple(batch["action_keys"][index]) == dataset.action_keys
        label_index = batch["label_index"][index].item()
        assert batch["action_keys"][index][label_index] == sample["label_action_key"]
        for name in ("action_values", "action_legal_mask", "current_state_abs_values", "current_state_null_mask"):
            torch.testing.assert_close(batch[name][index], sample[name])
