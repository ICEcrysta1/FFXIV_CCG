"""训练源批量编译、死亡标记、缓存隔离与精度回归测试。"""

from __future__ import annotations

from copy import deepcopy

import pytest
from ccg_config.json import write_json
from ccg_config.versions import (
    CACHE_FORMAT,
    CANONICAL_CONTEXT_SCHEMA_VERSION,
    COLUMN_SHARD_LAYOUT,
    TRAINING_SAMPLE_SCHEMA_VERSION,
)
from ccg_contracts.skill_vocab import SkillVocab
from ccg_fflogs_convert.source.reader import TrainingSourceReader
from ccg_fflogs_convert.training.history_bank import build_history_bank
from ccg_fixtures.scene import (
    build_test_scene_context,
    forced_movement_window_token,
    raid_buff_window_token,
    targetable_window_token,
)
from ccg_fixtures.training_cache import make_causal_source, make_sample_builder
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.serialization import safe_torch_load
from ccg_runtime.data.file_inventory import FileInventory


def _batch_source():
    from ccg_contracts.action_space import ActionSpace

    space = ActionSpace.from_job_tag("black_mage")
    metadata = {
        "player_state_feature_keys": [
            "previous_action_after.mp", "request_state.mp", "request_state.time_seconds",
        ],
        "buff_state_feature_keys": [],
        "target_buff_state_feature_keys": [
            "previous_action_after.target.current_gcd_dot_potency",
            "request_state.target.current_gcd_dot_potency",
        ],
        "resource_state_feature_keys": [],
        "skill_state_feature_keys": [
            f"{snapshot}.{key}.{field}"
            for snapshot in ("previous_action_after", "request_state") for key in space.action_keys
            for field in ("available", "current_charges", "next_cooldown_seconds")
        ],
    }

    def state(player, dot, index):
        return {
            "player_state": list(player), "buff_state": [], "target_buff_state": list(dot),
            "resource_state": [],
            "skill_state": [value for position in range(2 * len(space.action_keys))
                            for value in ((position + index) % 2, 1, 15.0 * index)],
        }

    history_tokens = [
        state(player, dot, index)
        for index, (player, dot) in enumerate((
            ((None, 10000.0, 0.0), (0.0, 0.0)),
            ((7500.0, 7600.0, 1.0), (30.0, 60.0)),
            ((7600.0, None, 2.0), (60.0, 120.0)),
            ((None, 7300.0, 3.0), (120.0, 180.0)),
            ((7000.0, 7100.0, 4.0), (180.0, 240.0)),
        ))
    ]
    current_tokens = [
        state(player, dot, index)
        for index, (player, dot) in enumerate((
            ((None, 9000.0, -0.0), (-0.0, 0.0)),
            ((8000.0, 8100.0, 1.0), (15.0, 30.0)),
            ((8300.0, None, 2.0), (30.0, 60.0)),
            ((8000.0, 8200.0, 3.0), (90.0, 150.0)),
            ((8100.0, 8300.0, 4.0), (120.0, 180.0)),
            ((8200.0, 8400.0, 5.0), (180.0, 240.0)),
            ((7100.0, 7200.0, 6.0), (240.0, 300.0)),
        ))
    ]
    scene = build_test_scene_context(
        targetable_tokens=[
            targetable_window_token(1800.0, 2400.0, targetable=True, segment_kind="combat"),
        ],
        forced_movement_tokens=[forced_movement_window_token(1805.0, 1808.0)],
        raid_buff_tokens=[raid_buff_window_token(1820.0, 1840.0)],
    )
    severities = ((), ("minor", "medium", "major"), (), ("major",), ("minor", "medium"), (), ("medium",))
    samples = []
    for index, length in enumerate((0, 1, 1, 3, 3, 4, 5)):
        history_skills = [
            {"skill_id": 0, "skill_key": "ogcd_wait", "kind": 0, "potency": row + 0.5}
            for row in range(length)
        ]
        context = {
            "job_tag": "black_mage", "schema_version": CANONICAL_CONTEXT_SCHEMA_VERSION,
            "history_cursor": length, "scene_context": deepcopy(scene),
            "skill_history_context": history_skills,
            "state_history_context": {
                **deepcopy(metadata), "tokens": deepcopy(history_tokens[:length]),
                "execution_metrics": [{"cumulative_dot_potency": float(row * 60)} for row in range(length)],
            },
            "current_state_context": {**deepcopy(metadata), "tokens": [current_tokens[index]]},
            "action_keys": list(space.action_keys), "action_legal_mask": [True] * len(space.action_keys),
            "action_values": [index + 1.0 + position / 7 for position in range(len(space.action_keys))],
        }
        samples.append({
            "step": index + 1, "source_step": index + 1, "time_offset": index + 0.25,
            "context": context,
            "label": {
                "action_key": "ogcd_wait", "action_index": space.action_keys.index("ogcd_wait"),
                "raw_event_index": None if index in (0, 5) else 100 + index,
                "quality_labels": [{"reason_id": f"quality_{level}", "severity": level} for level in severities[index]],
            },
        })
    return {
        "sample_schema_version": TRAINING_SAMPLE_SCHEMA_VERSION, "job_tag": "black_mage",
        "fight_id": "incremental_batch_regression", "fight_scene_context": scene,
        "annotation_status": "partial", "ranking": {"percentile": 97.5, "percentile_bucket": "90-100"},
        "samples": samples,
    }


def _batch_components(int_dtype_name="int32", float_dtype_name="float32"):
    from ccg_contracts.skill_vocab import SkillVocab
    from ccg_fflogs_convert.source.reader import TrainingSourceReader
    from ccg_fflogs_convert.training.history_bank import build_history_bank
    from ccg_fflogs_convert.training.sample_builder import TrainingSampleBuilder

    payload = _batch_source()
    reader = TrainingSourceReader(payload)
    int_dtype, float_dtype = getattr(torch, int_dtype_name), getattr(torch, float_dtype_name)
    bank = build_history_bank(
        reader, normalizer=None, skill_vocab=SkillVocab.build_from_job_tag(reader.job_tag),
        skill_feature_names=reader.skill_feature_names, int_dtype=int_dtype, float_dtype=float_dtype,
    )
    builder = TrainingSampleBuilder(
        int_dtype=int_dtype, float_dtype=float_dtype, num_actions=reader.num_actions,
        history_bank=bank, ranking=reader.ranking, annotation_status=reader.annotation_status,
    )
    return payload, reader, bank, builder


def test_death_marker_prefix_is_independent_of_equal_skill_history_lengths():
    from ccg_fflogs_convert.source.reader import TrainingSourceReader

    payload = _batch_source()
    marker = {"token": "<dead/>", "timestamp": 2.0, "after_history_length": 1, "step": 3}
    payload["history_markers"] = [marker]
    reader = TrainingSourceReader(payload)
    assert reader.history_length(1) == reader.history_length(2) == 1
    assert reader.history_markers(1) == ()
    assert reader.history_markers(2) == (marker,)
    reader.history_markers(2)[0]["token"] = "changed"
    reader.history_marker_bank[0]["step"] = 1
    assert reader.history_markers(2) == (marker,)
    assert TrainingSourceReader(_batch_source()).history_marker_bank == ()


@pytest.mark.parametrize("change", [
    {"token": "fire_iii"}, {"timestamp": float("nan")}, {"timestamp": True},
    {"step": 0}, {"step": 8}, {"step": True},
    {"after_history_length": -1}, {"after_history_length": True}, {"after_history_length": 2},
])
def test_source_reader_rejects_invalid_death_marker_boundaries(change):
    from ccg_fflogs_convert.source.reader import TrainingSourceReader

    payload = _batch_source()
    payload["history_markers"] = [{
        "token": "<dead/>", "timestamp": 2.0, "after_history_length": 1, "step": 3, **change,
    }]
    with pytest.raises(ValueError, match="history marker"):
        TrainingSourceReader(payload)


@pytest.mark.parametrize("field,value", [("timestamp", 1.0), ("step", 2), ("after_history_length", 0)])
def test_source_reader_rejects_reordered_death_markers(field, value):
    from ccg_fflogs_convert.source.reader import TrainingSourceReader

    payload = _batch_source()
    payload["history_markers"] = [
        {"token": "<dead/>", "timestamp": 2.0, "after_history_length": 1, "step": 3},
        {"token": "<dead/>", "timestamp": 4.0, "after_history_length": 3, "step": 5, field: value},
    ]
    with pytest.raises(ValueError, match="history marker"):
        TrainingSourceReader(payload)


def test_death_markers_roundtrip_pt_without_entering_numeric_history(tmp_path):
    from ccg_data.cache.compiled_cache import (
        CompiledCacheReader,
        CompiledShardCache,
    )
    from ccg_fflogs_convert.cache.writer import write_compiled_cache_stream
    from ccg_fflogs_convert.source.reader import TrainingSourceReader

    payload, _, bank, builder = _batch_components()
    payload["history_markers"] = [
        {"token": "<dead/>", "timestamp": 2.0, "after_history_length": 1, "step": 3},
        {"token": "<dead/>", "timestamp": 4.0, "after_history_length": 3, "step": 5},
    ]
    source_reader = TrainingSourceReader(payload)
    source = tmp_path / "source.json"
    write_json(source, {})
    cache = tmp_path / "markers.compiled.pt"
    shard_cache = CompiledShardCache()
    written = write_compiled_cache_stream(
        cache, source, source_stamp=FileInventory.snapshot([source]),
        signature={}, config_dependencies={}, reader=source_reader,
        sample_batches=(builder.build_batch(source_reader, start, min(start + 2, source_reader.num_samples))
                        for start in range(0, source_reader.num_samples, 2)),
        num_samples=source_reader.num_samples, vocab_signature=(), shard_size=2, history_bank=bank,
        shard_cache=shard_cache,
    )
    assert len(shard_cache) == 0
    stored = safe_torch_load(cache)
    assert stored["history_markers"] == tuple(payload["history_markers"])
    assert set(stored["history_bank"]) == set(bank)
    restored_cache = CompiledShardCache()
    restored = CompiledCacheReader(stored, cache_path=cache, shard_cache=restored_cache)
    assert len(restored_cache) == 0
    for index in range(source_reader.num_samples):
        expected = source_reader.history_markers(index)
        assert written.history_markers(index) == restored.history_markers(index) == expected
        _assert_compiled_equal(builder.build(source_reader, index), restored.sample(index))
    restored.sample(0)["scene_vectors"][0, 0] += 1
    restored.sample(0)["scene_types"][0] += 1
    restored.sample(0)["action_keys"].append("caller_only")
    _assert_compiled_equal(builder.build(source_reader, 1), restored.sample(1))
    assert restored.history_markers(1) == ()
    assert len(restored.history_markers(2)) == len(restored.history_markers(3)) == 1
    assert len(restored.history_markers(4)) == 2
    restored.history_markers(4)[0]["token"] = "changed"
    assert restored.history_markers(4) == tuple(payload["history_markers"])

    with pytest.raises(TypeError, match="history marker"):
        CompiledCacheReader(dict(stored, history_markers=None), cache_path=cache, shard_cache=CompiledShardCache())
    corrupted = dict(stored, history_markers=({**payload["history_markers"][0], "after_history_length": 2},))
    reader = CompiledCacheReader(corrupted, cache_path=cache, shard_cache=CompiledShardCache())
    with pytest.raises(ValueError, match="history marker"):
        reader.history_markers(2)
    with pytest.raises(ValueError, match="history marker"):
        reader.history_markers(2, sample=reader.sample(2))
    corrupted = dict(stored)
    corrupted.pop("history_markers")
    with pytest.raises(KeyError, match="history_markers"):
        CompiledCacheReader(corrupted, cache_path=cache, shard_cache=CompiledShardCache())


def test_compiled_shard_preserves_variable_scenes_and_rejects_damaged_columns(tmp_path):
    """兼容旧分片逐行的场景长度与质量等级，损坏的列不能错配到相邻样本。"""
    from ccg_fflogs_convert.cache.writer import write_compiled_cache_stream

    _, source, bank, builder = _batch_components("int64", "bfloat16")
    rows = builder.build_batch(source, 0, source.num_samples)
    for key in ("scene_vectors", "scene_types"):
        rows[1][key] = rows[1][key][:0]
        rows[3][key] = rows[3][key][:1]
    source_path = tmp_path / "source.json"
    write_json(source_path, {})
    reader = write_compiled_cache_stream(
        tmp_path / "mixed.compiled.pt", source_path, source_stamp=FileInventory.snapshot([source_path]),
        signature={}, config_dependencies={},
        reader=source, sample_batches=[rows], num_samples=len(rows), vocab_signature=(),
        shard_size=len(rows), history_bank=bank,
    )
    packed = safe_torch_load(reader.shard_paths[0])
    assert packed["shard_layout"] == COLUMN_SHARD_LAYOUT
    legacy = {"cache_format": CACHE_FORMAT, "shard_index": 0, "samples": rows}
    _assert_compiled_equal(reader.decode_shard(legacy, 0), reader.samples(range(len(rows))))

    fields = {**packed["fields"], "unused": [None] * len(rows)}
    _assert_compiled_equal(reader.decode_shard({**packed, "fields": fields}, 0), rows)
    fields.pop("label_index")
    with pytest.raises(ValueError, match="sample fields"):
        reader.decode_shard({**packed, "fields": fields}, 0)

    for key in ("quality_offsets", "scene_offsets"):
        with pytest.raises(ValueError):
            reader.decode_shard({**packed, key: [*packed[key][:-1], packed[key][-1] + 1]}, 0)
        with pytest.raises(ValueError):
            reader.decode_shard({k: v for k, v in packed.items() if k != key}, 0)
    columns = packed["columns"]
    with pytest.raises(ValueError):
        reader.decode_shard({**packed, "columns": {**columns, "action_values": columns["action_values"][:-1]}}, 0)


def test_training_reads_visible_death_tokens_and_relocates_random_history_crops(tmp_path):
    from ccg_contracts.action_space import ActionSpace
    from ccg_data.collator import TrainingCollator
    from ccg_data.dataset import TrainingDataset
    from ccg_data.encoding.normalizer import Normalizer
    from ccg_fixtures.training_cache import write_test_compiled_cache

    payload = _batch_source()
    for sample in payload["samples"]:
        sample["label"]["quality_labels"] = []
        for skill in sample["context"]["skill_history_context"]:
            skill["max_charges"] = 1
    payload["history_markers"] = [
        {"token": "<dead/>", "timestamp": 0.0, "after_history_length": 0, "step": 1},
        {"token": "<dead/>", "timestamp": 2.0, "after_history_length": 1, "step": 3},
        {"token": "<dead/>", "timestamp": 2.1, "after_history_length": 1, "step": 3},
        {"token": "<dead/>", "timestamp": 3.0, "after_history_length": 2, "step": 4},
        {"token": "<dead/>", "timestamp": 4.0, "after_history_length": 3, "step": 5},
    ]
    source = tmp_path / "source.json"
    write_json(source, {})
    normalizer = Normalizer()
    options = {"normalizer": normalizer, "int_dtype": torch.int32, "float_dtype": torch.float32}
    write_test_compiled_cache(source, payload, tmp_path / "cache", options)
    options.update(cache_dir=tmp_path / "cache", expected_action_space=ActionSpace.from_job_tag("black_mage"))
    dataset = TrainingDataset([source], context_capacity=32, history_reset_keep=1, **options)
    collator = TrainingCollator(int_dtype=torch.int32, index_dtype=torch.int64, float_dtype=torch.float32)
    samples = dataset.__getitems__([4, 2, 0, 1, 4])
    batch = collator(samples)
    assert batch["history_dead_positions"].dtype == torch.int64
    assert batch["history_dead_mask"].dtype == torch.bool
    assert [positions[mask].tolist() for positions, mask in zip(
        batch["history_dead_positions"], batch["history_dead_mask"], strict=True,
    )] == [[0, 1, 1, 2, 3], [0, 1, 1], [0], [0], [0, 1, 1, 2, 3]]
    assert samples[1]["history_length"] == samples[3]["history_length"] == 1
    assert samples[2]["history_length"] == 0

    class KeepOne:
        def random(self):
            return 0.0

        def randint(self, low, high):
            assert (low, high) == (1, 2)
            return 1

    cropped = TrainingCollator(
        history_truncation_enabled=True, history_truncation_probability=1.0, rng=KeepOne(),
        int_dtype=torch.int32, index_dtype=torch.int64, float_dtype=torch.float32,
    )([samples[0]])
    assert cropped["history_lengths"].tolist() == [1]
    assert cropped["history_dead_positions"].tolist() == [[0, 1]]
    assert cropped["history_dead_mask"].tolist() == [[True, True]]
    assert samples[0]["history_length"] == 3
    assert cropped["history_bank_skill_ids"] is batch["history_bank_skill_ids"]

    # 相同动作 cursor 的下一样本新收到死亡时可触发分块重置；乱序读取不改变结果。
    tight = TrainingDataset([source], context_capacity=14, history_reset_keep=1, **options)
    assert [sample["history_length"] for sample in tight.__getitems__([4, 3, 4, 3])] == [1, 3, 1, 3]
    tight_batch = collator([tight[4]])
    assert tight_batch["history_dead_positions"].tolist() == [[0, 1]]
    assert tight_batch["history_dead_mask"].tolist() == [[True, True]]

    bounded = TrainingDataset([source], context_capacity=32, history_reset_keep=1, max_history=1, **options)
    assert collator([bounded[4]])["history_dead_positions"].tolist() == [[0, 1]]
    current_only = TrainingDataset([source], context_capacity=32, history_reset_keep=1, max_history=0, **options)
    no_actions = collator([current_only[4], current_only[0]])
    assert no_actions["history_lengths"].tolist() == [0, 0]
    assert no_actions["history_dead_positions"].tolist() == [[0], [0]]
    assert no_actions["history_dead_mask"].tolist() == [[True], [True]]


def _assert_compiled_equal(left, right):

    if isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor)
        assert left.dtype == right.dtype and left.shape == right.shape
        # FP32/低精度的符号零也须保留，不能只依赖浮点 ==。
        assert torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_compiled_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert type(left) is type(right) and len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            _assert_compiled_equal(a, b)
    else:
        assert left == right


@pytest.mark.parametrize("float_dtype_name", ["float32", "bfloat16", "float16"])
@pytest.mark.parametrize("normalize", [False, True])
def test_history_skill_features_keep_fp32_through_collation_and_context_encoding(
    float_dtype_name, normalize,
):
    """低精度缓存也必须保留技能数值差异，并能直接进入正式上下文编码。"""
    from ccg_contracts.context_fields import ENCODING_BANK_FIELDS
    from ccg_contracts.skill_vocab import SkillVocab
    from ccg_data.collator import TrainingCollator
    from ccg_data.encoding.context_encoding import ContextEncoder
    from ccg_data.encoding.normalization import NormalizerConfig
    from ccg_data.encoding.normalizer import Normalizer
    from ccg_fflogs_convert.source.reader import TrainingSourceReader
    from ccg_fflogs_convert.training.history_bank import build_history_bank
    from ccg_fflogs_convert.training.sample_builder import TrainingSampleBuilder

    payload = _batch_source()
    # 这两个威力值在 FP16/BF16 原料阶段就会合并，事后转回 FP32 无法恢复。
    potencies = (1000.125, 1000.25)
    for sample in payload["samples"]:
        for index, row in enumerate(sample["context"]["skill_history_context"]):
            row["max_charges"] = 1
            if index < len(potencies):
                row["potency"] = potencies[index]
    reader = TrainingSourceReader(payload)
    float_dtype = getattr(torch, float_dtype_name)
    normalizer_config = NormalizerConfig()
    normalizer = Normalizer(normalizer_config)
    normalizer.ensure_job_resources(reader.job_tag)
    bank = build_history_bank(
        reader, normalizer=normalizer if normalize else None,
        skill_vocab=SkillVocab.build_from_job_tag(reader.job_tag),
        skill_feature_names=reader.skill_feature_names, int_dtype=torch.int32, float_dtype=float_dtype,
    )
    assert bank["skill_features"].dtype == torch.float32
    assert bank["skill_potencies"].dtype == bank["cumulative_dot_potencies"].dtype == float_dtype
    builder = TrainingSampleBuilder(
        int_dtype=torch.int32, float_dtype=float_dtype, num_actions=reader.num_actions,
        history_bank=bank, ranking=reader.ranking, annotation_status=reader.annotation_status,
    )
    samples = builder.build_batch(reader, 0, 4)
    for sample in samples:
        sample["scene_abs_values"] = sample.pop("scene_vectors")
        sample["history_bank_id"] = "fp32_skill_features"
        sample["history_bank_action_keys"] = bank["action_keys"]
        for field in ENCODING_BANK_FIELDS:
            sample[f"history_bank_{field.name}"] = bank[field.name]
    batch = TrainingCollator(
        int_dtype=torch.int32, index_dtype=torch.int64, float_dtype=float_dtype,
    )(samples)
    encoded = ContextEncoder(
        normalizer, reader.schema, layout=reader.schema.state_layout(reader.action_keys),
    ).encode(batch)
    assert encoded["history_skill_features"].dtype == torch.float32
    assert torch.count_nonzero(encoded["history_skill_features"][0]) == 0
    expected = torch.tensor(potencies, dtype=torch.float32)
    if normalize:
        expected /= normalizer_config.current_potency_max
    potency_index = reader.skill_feature_names.index("potency")
    actual = encoded["history_skill_features"][3, :2, potency_index]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual[0] != actual[1]


@pytest.mark.parametrize("int_dtype_name", ["int32", "int64"])
@pytest.mark.parametrize("float_dtype_name", ["float32", "bfloat16"])
@pytest.mark.parametrize("shard_size", [1, 3, 7])
def test_batch_compile_matches_each_sample_bitwise_across_shards_and_dtypes(
    int_dtype_name, float_dtype_name, shard_size,
):
    """逐样本构建为基准，跨 shard 的批量向量化不能改变任何字段或 dtype。"""
    _payload, reader, _bank, builder = _batch_components(int_dtype_name, float_dtype_name)
    expected = [builder.build(reader, index) for index in range(reader.num_samples)]
    actual = []
    for start in range(0, reader.num_samples, shard_size):
        actual.extend(builder.build_batch(reader, start, min(start + shard_size, reader.num_samples)))
    _assert_compiled_equal(expected, actual)

    assert actual[0]["history_length"] == 0
    assert torch.equal(actual[0]["current_state_delta_reset_mask"], ~actual[0]["current_state_null_mask"])
    assert actual[3]["current_state_delta_values"][:2].tolist() == [400.0, 8200.0]
    assert actual[3]["current_state_delta_reset_mask"][:2].tolist() == [False, True]
    assert actual[2]["current_state_null_mask"][1].item() is True
    assert actual[2]["current_state_delta_values"][1].item() == 0.0
    assert actual[1]["quality_label_levels"].tolist() == [1, 2, 3]
    assert [sample["metadata"]["quality_label_status"] for sample in actual] == [
        "synthetic", "attributed_label", "no_attributed_label", "attributed_label",
        "attributed_label", "synthetic", "attributed_label",
    ]
    assert actual[0]["scene_vectors"].dtype == torch.float32
    assert actual[0]["scene_vectors"][0, :3].tolist() == [1800.0, 2400.0, 600.0]
    assert actual[0]["scene_types"].unique().numel() == 3
    assert actual[0]["action_values"].dtype == getattr(torch, float_dtype_name)
    assert actual[0]["scene_types"].dtype == getattr(torch, int_dtype_name)


@pytest.mark.parametrize("int_dtype_name", ["int32", "int64"])
@pytest.mark.parametrize("float_dtype_name", ["float32", "bfloat16"])
def test_batch_compiled_tensor_mutation_keeps_other_samples_reader_source_and_bank_isolated(
    int_dtype_name, float_dtype_name,
):
    """行视图允许共享 storage，但不能重叠；场景与监督 tensor 也不得串改样本。"""
    payload, reader, bank, builder = _batch_components(int_dtype_name, float_dtype_name)
    samples = builder.build_batch(reader, 0, 3) + builder.build_batch(reader, 3, reader.num_samples)
    unchanged_samples = deepcopy(samples)
    unchanged_payload, unchanged_bank = deepcopy(payload), deepcopy(bank)
    current_before = reader.current_state_matrix(1, dtype=torch.float32)
    scene_before = reader.scene_tokens(1, float_dtype=torch.float32, int_dtype=getattr(torch, int_dtype_name))

    for value in samples[1].values():
        if isinstance(value, torch.Tensor) and value.numel():
            flattened = value.view(-1)
            flattened[0] = not bool(flattened[0]) if value.dtype == torch.bool else flattened[0] + 1
    samples[1]["action_keys"].append("caller_only")
    samples[1]["quality_labels"].append({"severity": "caller_only"})

    for index in (0, 2, 3, 4, 5, 6):
        _assert_compiled_equal(samples[index], unchanged_samples[index])
    assert payload == unchanged_payload
    _assert_compiled_equal(bank, unchanged_bank)
    current_after = reader.current_state_matrix(1, dtype=torch.float32)
    for field in ("base_values", "base_null_mask", "skill_state"):
        _assert_compiled_equal(getattr(current_before, field), getattr(current_after, field))
    _assert_compiled_equal(scene_before, reader.scene_tokens(
        1, float_dtype=torch.float32, int_dtype=getattr(torch, int_dtype_name),
    ))


def test_cached_current_batch_returns_fresh_tensors_and_public_reader_still_reads_current_payload():
    """内部批量缓存不能通过返回值被改写，原公开单样本读取仍反映调用方修改。"""
    payload, reader, _bank, _builder = _batch_components()
    first = reader.current_state_batch(0, 3, dtype=torch.float32)
    expected = [reader.current_state_matrix(index, dtype=torch.float32) for index in range(3)]
    first.base_values[0, 1] = -123.0
    first.base_null_mask[0, 1] = True
    first.skill_state[0, 0] = 1 - first.skill_state[0, 0]
    repeated = reader.current_state_batch(0, 3, dtype=torch.float32)

    for field in ("base_values", "base_null_mask", "skill_state"):
        _assert_compiled_equal(getattr(repeated, field), torch.cat([getattr(item, field) for item in expected]))
    payload["samples"][0]["context"]["current_state_context"]["tokens"][0]["player_state"][1] = 9123.0
    assert reader.current_state_matrix(0, dtype=torch.float32).base_values[0, 1].item() == 9123.0


def test_batch_compile_empty_ranges_do_not_create_samples():
    _payload, reader, _bank, builder = _batch_components()
    assert builder.build_batch(reader, 0, 0) == []
    assert builder.build_batch(reader, reader.num_samples, reader.num_samples) == []


def test_empty_history_and_wait_only_history_share_stable_skill_schema():
    empty = TrainingSourceReader(make_causal_source())
    wait = TrainingSourceReader(make_causal_source(history_length=1))
    assert empty.schema == wait.schema
    assert empty.skill_feature_names == wait.skill_feature_names
    assert len(empty.skill_feature_names) == 16
    assert not {"available_charges", "next_cooldown_seconds"}.intersection(empty.skill_feature_names)
    assert "time_seconds" not in empty.skill_feature_names
    assert "time_seconds" not in empty.schema.skill_history_fields
    empty_sample = make_sample_builder(empty).build(empty, 0)
    wait_sample = make_sample_builder(wait).build(wait, 1)
    assert empty_sample["history_length"] == 0
    assert wait_sample["history_length"] == 1
    assert empty_sample["current_state_abs_values"].shape == (empty.schema.state_layout(empty.action_keys).base_state_dim,)
    assert wait_sample["current_state_delta_values"].tolist() == [0.0] * empty.schema.state_layout(empty.action_keys).base_state_dim
    assert empty_sample["label_index"] == wait_sample["label_index"] == empty.action_keys.index("ogcd_wait")
    assert all("candidate" not in key for key in empty_sample)
    assert not any(key.startswith("history_skill") for key in empty_sample)


def test_current_state_preserves_explicit_missing_values_without_action_dimension():
    payload = make_causal_source()
    payload["samples"][0]["context"]["current_state_context"]["tokens"][0]["player_state"] = [None, None, 0.0]
    reader = TrainingSourceReader(payload)
    raw = reader.current_state_matrix(0, dtype=torch.float32)
    assert raw.base_values.tolist() == [[0.0] * 5]
    assert raw.base_null_mask.tolist() == [[True, True, False, False, False]]
    sample = make_sample_builder(reader).build(reader, 0)
    assert sample["current_state_null_mask"].tolist() == [True, True, False, False, False]
    assert sample["current_state_abs_values"].tolist() == [0.0] * 5
    assert sample["current_state_delta_values"].tolist() == [0.0] * 5
    assert sample["current_state_delta_reset_mask"].tolist() == [False, False, True, True, True]


def test_sample_rejects_misaligned_fixed_output_label():
    payload = make_causal_source()
    payload["samples"][0]["label"]["action_index"] = 0
    reader = TrainingSourceReader(payload)
    with pytest.raises(ValueError, match="does not match output index"):
        make_sample_builder(reader).build(reader, 0)


def test_request_time_values_are_supervision_and_do_not_create_skill_inputs():
    payload = make_causal_source()
    reader = TrainingSourceReader(payload)
    baseline = make_sample_builder(reader).build(reader, 0)
    context = payload["samples"][0]["context"]
    context["action_values"][0] = 3.0
    reader = TrainingSourceReader(payload)
    changed = make_sample_builder(reader).build(reader, 0)
    assert changed["action_values"][0].item() == 3.0
    assert torch.equal(changed["current_state_abs_values"], baseline["current_state_abs_values"])
    assert changed["history_length"] == 0


def test_execution_metrics_are_independent_of_model_state_and_not_model_features():
    payload = make_causal_source(history_length=1)
    context = payload["samples"][1]["context"]
    context["state_history_context"]["execution_metrics"][0]["cumulative_dot_potency"] = 123.0
    context["state_history_context"]["tokens"][0]["target_buff_state"] = [1.0, 2.0]
    reader = TrainingSourceReader(payload)
    sample = make_sample_builder(reader).build(reader, 1)
    bank = build_history_bank(reader, normalizer=None,
                              skill_vocab=SkillVocab.build_from_job_tag(reader.job_tag),
                              skill_feature_names=reader.skill_feature_names,
                              int_dtype=torch.int32, float_dtype=torch.float32)
    assert bank["cumulative_dot_potencies"].tolist() == [0.0, 123.0]
    assert bank["state_abs_values"][1, -2:].tolist() == [1.0, 2.0]
    assert sample["history_end"] == 2
