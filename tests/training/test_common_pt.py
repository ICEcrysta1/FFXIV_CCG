"""训练公共层 PT、compiled cache 与 batch 测试。"""

from __future__ import annotations

import pytest

from common.game.config import load_project_config
from common.game.skills import SkillBook
from common.policy.data import ActionSpace, CompiledCacheReader, Normalizer, SkillVocab
from common.policy.data.cache.compiled_cache import (
    CACHE_FORMAT,
    CACHE_PICKLE_PROTOCOL,
    CompiledShardCache,
    build_cache_signature,
    cache_path_for_source,
    load_compiled_cache,
)
from common.policy.data.cache.prepared_sources import select_prepared_validation_sources
from common.pytorch.precision import load_precision_config
from common.pytorch.serialization import safe_torch_load
from tests.training._causal_fixtures import (
    make_data_spec,
    make_input_contract,
    make_state_groups,
)
from tests.training._common_fixtures import (
    enabled_black_mage_config,
    make_dataset,
    make_demo_pt,
    make_illegal_action_pt,
    write_test_compiled_cache,
)
from training import (
    ShardBatchSampler,
    TrainingCollator,
    TrainingDataset,
    WeightedShardBatchSampler,
)
from training.config import RunConfig
from training.loop import build_dataloaders
from training.loop.dataloaders import _build_batch_sampler


def test_precision_config_separates_value_and_operator_index_dtypes(tmp_path):
    torch = pytest.importorskip("torch")
    config_path = tmp_path / "precision.yaml"
    config_path.write_text(
        "precision:\n  int_dtype: int32\n  index_dtype: int64\n  float_dtype: float32\n",
        encoding="utf-8", newline="\n",
    )
    precision = load_precision_config(config_path)
    assert precision.resolve_int_dtype() == torch.int32
    assert precision.resolve_index_dtype() == torch.int64
    assert precision.resolve_float_dtype() == torch.float32

    config_path.write_text(
        "precision:\n  int_dtype: int32\n  index_dtype: int32\n  float_dtype: float32\n",
        encoding="utf-8", newline="\n",
    )
    with pytest.raises(ValueError, match="index_dtype"):
        load_precision_config(config_path)


def test_training_dataset_accepts_single_and_multi_sample_pt_with_same_contract(tmp_path):
    pytest.importorskip("torch")
    single_pt = make_demo_pt(tmp_path, ["fire_iii"], fight_id="single_demo")
    multi_pt = make_demo_pt(tmp_path, ["fire_iii", "fire_iv"], fight_id="multi_demo")

    dataset = make_dataset([single_pt, multi_pt])

    assert len(dataset) == 3
    assert dataset.skill_feature_names


def test_training_dataset_returns_grouped_sample_and_uses_config_vocab(tmp_path):
    pytest.importorskip("torch")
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


def test_training_dataset_compiles_and_reuses_disk_cache(tmp_path):
    pytest.importorskip("torch")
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
    torch = pytest.importorskip("torch")
    source_path = tmp_path / "source.json"
    source_path.write_text("{}", encoding="utf-8")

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


def test_compiled_history_and_current_state_use_compact_state_contract(tmp_path):
    """真实 Rust 转换生成的当前请求与完整历史 bank 必须同时采用新输入维度。"""
    torch = pytest.importorskip("torch")
    source_path = make_demo_pt(tmp_path, ["fire_iii", "fire_iv"], fight_id="seconds_contract")
    dataset = make_dataset([source_path])
    sample = dataset[1]
    removed_fields = {
        "gcd_index", "fight_remaining_seconds", "gcd_remaining_gcds",
        "weave_window_gcds", "ogcd_window_gcds", "downtime_remaining_gcds",
        "gcd_remaining_seconds", "weave_window_seconds", "ogcd_window_seconds",
        "next_untargetable_in_gcds", "remaining_gcds",
        "ogcds_weaved", "max_ogcd_per_window", "mp_ratio",
    }

    assert "gcd_index" not in dataset.skill_feature_names
    assert len(dataset.skill_feature_names) == 16
    assert "time_seconds" not in dataset.skill_feature_names
    assert "available_charges" not in dataset.skill_feature_names
    assert "next_cooldown_seconds" not in dataset.skill_feature_names
    assert "max_charges" in dataset.skill_feature_names
    assert "job_resources_consumed.polyglot" in dataset.skill_feature_names
    assert dataset.base_state_dim == 80
    assert dataset.state_dim == 230
    groups = {group.group_key: group.feature_keys for group in dataset.schema.state_groups}
    assert groups["skill_state"] == tuple(
        f"{snapshot}.{key}.{field}"
        for snapshot in ("previous_action_after", "request_state")
        for key in dataset.action_keys
        for field in ("available", "current_charges", "next_cooldown_seconds")
    )
    player_keys = groups["player_state"]
    assert len(player_keys) == 16
    assert "previous_action_after.current_gcd_seconds" in player_keys
    assert "request_state.downtime_remaining_seconds" in player_keys
    assert len(groups["buff_state"]) == 40
    assert len(groups["target_buff_state"]) == 10
    resource_keys = groups["resource_state"]
    assert len(resource_keys) == 14
    assert all(key.startswith("previous_action_after.") for key in resource_keys[:7])
    assert all(key.startswith("request_state.") for key in resource_keys[7:])
    assert not any(
        key.rsplit(".", 1)[-1] in removed_fields or key.endswith("_gcds")
        or key.startswith("consumed.") or ".manaward." in key or ".surecast." in key or "cumulative" in key
        for group in dataset.state_layout.base_groups
        for key in group.feature_keys
    )
    assert sample["history_bank_skill_features"].shape[-1] == 16
    for prefix in ("history_bank", "current"):
        assert sample[f"{prefix}_state_abs_values"].shape[-1] == 80
        assert sample[f"{prefix}_state_skill_state"].shape[-1] == 150
        assert sample[f"{prefix}_state_skill_state"].dtype == torch.float32
        assert sample[f"{prefix}_state_null_mask"].shape == sample[f"{prefix}_state_abs_values"].shape


@pytest.mark.parametrize("old_contract", ["cache_format", "conversion_version", "unstable_history_order", "movement_windows", "cumulative_state_format", "cumulative_state_conversion", "same_timestamp_revival", "ordinary_revival_only", "umbral_soul_downtime_only", "party_damage_only_downtime", "party_cast_only_recovery", "skill_time", "mp_ratio"])
def test_previous_state_layout_cache_is_rejected(tmp_path, old_contract):
    """旧输入字段缓存不可复用，即使 raw 文件身份和其余编译参数一致。"""
    torch = pytest.importorskip("torch")
    from common.policy.data.schema import (
        SceneWindowSchema,
        StateFeatureGroup,
        TrainingSchema,
    )

    source_path = make_demo_pt(tmp_path, ["fire_iii", "fire_iv"], fight_id="old_progress_cache")
    cache_path = cache_path_for_source(tmp_path / ".cache", source_path)
    payload = safe_torch_load(cache_path, safe_globals=(SceneWindowSchema, StateFeatureGroup, TrainingSchema))
    signature = dict(payload["cache_signature"])
    if old_contract == "cache_format":
        payload["cache_format"] = "raw_json_compiled_samples_v20_causal_state"
    elif old_contract == "conversion_version":
        payload["cache_signature"]["conversion_version"] = "raw_json_to_compiled_v22_stable_history"
    elif old_contract == "unstable_history_order":
        # 字段宽度与存储格式相同，但旧版本可能遗漏等待或重复真实技能。
        payload["cache_signature"]["conversion_version"] = "raw_json_to_compiled_v21_causal_state"
    elif old_contract == "movement_windows":
        # 布局未变，但旧版本的移动点和历史状态不能用于新的坐标聚合规则。
        payload["cache_signature"]["conversion_version"] = "raw_json_to_compiled_v25_state_skill_availability"
    elif old_contract == "cumulative_state_format":
        payload["cache_format"] = "raw_json_compiled_samples_v23_state_skill_availability"
    elif old_contract == "cumulative_state_conversion":
        payload["cache_signature"]["conversion_version"] = "raw_json_to_compiled_v26_gcd_movement_windows"
    elif old_contract == "same_timestamp_revival":
        # 旧活动兜底会把死亡同刻的旧请求视为复活，状态和历史边界需要重建。
        payload["cache_signature"]["conversion_version"] = "raw_json_to_compiled_v28_player_lifecycle_party_downtime"
    elif old_contract == "ordinary_revival_only":
        # 旧复活事实不区分治疗 LB3，会错误地按普通比例恢复 MP。
        payload["cache_signature"]["conversion_version"] = "raw_json_to_compiled_v28_strict_player_lifecycle_party_downtime"
    elif old_contract == "umbral_soul_downtime_only":
        # 旧冻结技能表会把 Boss 可选中时的灵极魂标记为不可用。
        payload["cache_signature"]["conversion_version"] = "raw_json_to_compiled_v28_lb3_player_lifecycle_party_downtime"
    elif old_contract == "party_damage_only_downtime":
        # 旧停机窗口只采纳正伤害，场景和冻结技能可用性需要按全队 cast 重建。
        payload["cache_signature"]["conversion_version"] = "raw_json_to_compiled_v28_lb3_player_lifecycle_party_downtime_umbral_soul"
    elif old_contract == "party_cast_only_recovery":
        # 旧恢复边界只取 cast，会把真实起读请求圈进停机窗口。
        payload["cache_signature"]["conversion_version"] = "raw_json_to_compiled_v28_lb3_player_lifecycle_party_downtime_umbral_soul_party_cast_endpoints"
    elif old_contract == "mp_ratio":
        # 模拟旧 pickle 恢复 dataclass，恢复过程不会调用 __post_init__；保持宽度和签名不变。
        group = payload["schema"].state_groups[0]
        object.__setattr__(group, "feature_keys", tuple(
            "request_state.mp_ratio" if key == "request_state.mp" else key
            for key in group.feature_keys
        ))
    else:
        # 即使格式和签名冒用新版，旧技能时间列仍必须明确拒绝。
        payload["skill_feature_names"] = (*payload["skill_feature_names"], "time_seconds")
        bank = payload["history_bank"]
        bank["skill_features"] = torch.cat((bank["skill_features"], bank["skill_features"][:, :1]), dim=1)
    torch.save(payload, cache_path)

    assert load_compiled_cache(
        cache_path, source_path, signature=signature, shard_cache=CompiledShardCache(),
        expected_action_space=ActionSpace.from_job_tag("black_mage"),
    ) is None


def test_training_dataset_history_window_reuses_full_cache(tmp_path):
    pytest.importorskip("torch")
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


def test_compiled_cache_manifest_uses_mmap_for_history_bank(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pt_path = make_demo_pt(tmp_path, ["fire_iii", "fire_iv"], fight_id="manifest_mmap_demo")
    cache_dir = tmp_path / "cache"
    make_dataset([pt_path], cache_dir=cache_dir)

    import importlib

    compiled_cache_module = importlib.import_module("common.policy.data.cache.compiled_cache")
    original_load = compiled_cache_module.safe_torch_load
    mmap_values = []

    def tracking_load(path, **kwargs):
        mmap_values.append(bool(kwargs.get("mmap", False)))
        return original_load(path, **kwargs)

    monkeypatch.setattr(compiled_cache_module, "safe_torch_load", tracking_load)
    make_dataset([pt_path], cache_dir=cache_dir)

    assert mmap_values
    assert mmap_values[0] is True


@pytest.mark.parametrize(
    "corruption",
    [
        "none",
        "non_tensor_field",
        "tensor_action_keys",
        "shape_mismatch",
        "bank_size_mismatch",
        "missing_history_bank",
        "overflow_num_samples",
        "overflow_shard_size",
        "skill_width_mismatch",
        "skill_features_bfloat16",
        "skill_features_float16",
        "previous_sample_schema",
        "previous_context_schema",
        "removed_skill_field",
        "raw_state_dtype",
        "raw_state_nonfinite",
        "raw_state_width",
        "missing_delta",
        "reset_mask_dtype",
        "nonzero_sentinel",
        "missing_request_time",
        "null_bank_request_time",
        "nonempty_sentinel_action",
    ],
)
def test_corrupt_history_bank_manifest_falls_back_to_recompile(
    tmp_path, monkeypatch, corruption
):
    """有效 raw manifest 可读；只破坏指定字段后必须交给上层重编译。"""
    torch = pytest.importorskip("torch")
    import importlib

    compiled_cache_module = importlib.import_module("common.policy.data.cache.compiled_cache")
    cache_path = tmp_path / "corrupt.compiled.pt"
    cache_path.write_bytes(b"corrupt manifest")
    payload_num_samples = 2
    space = ActionSpace.from_job_tag("black_mage")
    schema = make_input_contract(make_data_spec(num_actions=len(space.action_keys), action_keys=space.action_keys,
                                               action_to_vocab_id=space.action_to_vocab_id, action_is_gcd=space.action_is_gcd)).schema
    state_dim = schema.state_layout(space.action_keys).base_state_dim
    history_bank = {
        "skill_ids": torch.zeros((2,), dtype=torch.int32),
        "skill_features": torch.zeros((2, 1)),
        "state_abs_values": torch.zeros((2, state_dim)),
        "state_delta_values": torch.zeros((2, state_dim)),
        "state_delta_reset_mask": torch.tensor([[False] * state_dim, [True] * state_dim]),
        "state_null_mask": torch.zeros((2, state_dim), dtype=torch.bool),
        "state_skill_state": torch.zeros((2, 6 * len(space.action_keys)), dtype=torch.float32),
        "action_keys": ("", "fire_iii"),
        "skill_potencies": torch.zeros((2,)),
        "cumulative_dot_potencies": torch.zeros((2,)),
    }
    if corruption == "non_tensor_field":
        history_bank["skill_features"] = []
    elif corruption == "tensor_action_keys":
        history_bank["action_keys"] = torch.zeros((2, 2), dtype=torch.int32)
    elif corruption == "shape_mismatch":
        history_bank["skill_ids"] = torch.zeros((1,), dtype=torch.int32)
    elif corruption == "bank_size_mismatch":
        payload_num_samples = 1
    elif corruption == "skill_width_mismatch":
        history_bank["skill_features"] = torch.zeros((2, 2))
    elif corruption in {"skill_features_bfloat16", "skill_features_float16"}:
        dtype = torch.bfloat16 if corruption == "skill_features_bfloat16" else torch.float16
        history_bank["skill_features"] = history_bank["skill_features"].to(dtype)
    elif corruption == "raw_state_dtype":
        history_bank["state_abs_values"] = history_bank["state_abs_values"].to(torch.bfloat16)
    elif corruption == "raw_state_nonfinite":
        history_bank["state_delta_values"][1, 1] = float("nan")
    elif corruption == "raw_state_width":
        history_bank["state_abs_values"] = torch.zeros((2, state_dim + 1))
    elif corruption == "missing_delta":
        history_bank.pop("state_delta_values")
    elif corruption == "reset_mask_dtype":
        history_bank["state_delta_reset_mask"] = history_bank["state_delta_reset_mask"].float()
    elif corruption == "nonzero_sentinel":
        history_bank["state_abs_values"][0, 0] = 1.0
    elif corruption == "missing_request_time":
        object.__setattr__(schema, "state_groups", make_state_groups({"player_state": tuple(f"field_{i}" for i in range(state_dim))}, space.action_keys))
    elif corruption == "null_bank_request_time":
        history_bank["state_null_mask"][1, 0] = True
    elif corruption == "nonempty_sentinel_action":
        history_bank["action_keys"] = ("fire_iv", "fire_iii")
    payload = {
        "cache_format": CACHE_FORMAT,
        "cache_signature": {},
        "schema": schema,
        "job_tag": "black_mage",
        "num_samples": payload_num_samples,
        "num_actions": len(space.action_keys),
        "skill_feature_names": ("potency",),
        "action_keys": space.action_keys,
        "action_to_vocab_id": space.action_to_vocab_id,
        "action_is_gcd": space.action_is_gcd,
        "shard_size": float("inf") if corruption == "overflow_shard_size" else 1,
        "shard_files": [],
        "history_bank": history_bank,
        "history_markers": (),
    }
    if corruption == "missing_history_bank":
        payload.pop("history_bank")
    elif corruption == "overflow_num_samples":
        payload["num_samples"] = float("inf")
    elif corruption == "previous_sample_schema":
        object.__setattr__(payload["schema"], "sample_schema_version", payload["schema"].sample_schema_version - 1)
    elif corruption == "previous_context_schema":
        object.__setattr__(payload["schema"], "context_schema_version", payload["schema"].context_schema_version - 1)
    elif corruption == "removed_skill_field":
        # 模拟旧 pickle 恢复 dataclass，恢复过程不会调用 __post_init__。
        object.__setattr__(payload["schema"], "skill_history_fields", ("potency", "time_seconds"))
    monkeypatch.setattr(
        compiled_cache_module,
        "safe_torch_load",
        lambda *args, **kwargs: payload,
    )

    reader = load_compiled_cache(
        cache_path,
        tmp_path / "source.json",
        signature={},
        expected_action_space=ActionSpace.from_job_tag("black_mage"),
        shard_cache=CompiledShardCache(),
    )
    assert (reader is not None) is (corruption == "none")


@pytest.mark.parametrize("scene_case", ["empty", "missing_values", "missing_types"])
def test_compiled_scene_reader_keeps_empty_scenes_and_rejects_missing_fields(tmp_path, scene_case):
    """空场景保留宽度和请求 dtype；缺字段必须在读取 shard 时拒绝。"""
    torch = pytest.importorskip("torch")

    source_path = make_demo_pt(tmp_path, ["fire_iii"], fight_id="scene_reader_boundary")
    dataset = make_dataset([source_path])
    reader = next(dataset.iter_source_readers())
    shard_path = reader.shard_paths[0]
    payload = safe_torch_load(shard_path)
    if scene_case == "empty":
        payload["scene_vectors"] = torch.empty((0, dataset.scene_dim), dtype=torch.float32)
        payload["scene_types"] = torch.empty((0,), dtype=torch.int32)
    else:
        payload.pop("scene_vectors" if scene_case == "missing_values" else "scene_types")
    torch.save(payload, shard_path, pickle_protocol=CACHE_PICKLE_PROTOCOL)

    if scene_case == "empty":
        values, types = reader.scene_tokens(0, float_dtype=torch.float16, int_dtype=torch.int64)
        assert values.shape == (0, dataset.scene_dim)
        assert types.shape == (0,)
        assert values.dtype == torch.float16
        assert types.dtype == torch.int64
    else:
        message = "scene_vectors must be raw finite FP32 values" if scene_case == "missing_values" else "scene_types shape or dtype mismatch"
        with pytest.raises(ValueError, match=message):
            reader.scene_tokens(0, float_dtype=torch.float16, int_dtype=torch.int64)


def test_empty_compiled_cache_accepts_sentinel_history_bank(tmp_path, monkeypatch):
    """空源缓存允许只保存 history bank 的 sentinel 行。"""
    torch = pytest.importorskip("torch")
    import importlib

    compiled_cache_module = importlib.import_module("common.policy.data.cache.compiled_cache")
    source_path = tmp_path / "source.json"
    source_path.write_text("{}", encoding="utf-8")
    cache_path = cache_path_for_source(tmp_path, source_path)
    cache_path.write_bytes(b"empty manifest")
    normalizer = Normalizer()
    signature = build_cache_signature(
        source_path, int_dtype=torch.int32, float_dtype=torch.float32,
        normalizer=normalizer, shard_size=1,
    )
    space = ActionSpace.from_job_tag("black_mage")
    schema = make_input_contract(make_data_spec(num_actions=len(space.action_keys), action_keys=space.action_keys,
                                               action_to_vocab_id=space.action_to_vocab_id, action_is_gcd=space.action_is_gcd)).schema
    state_dim = schema.state_layout(space.action_keys).base_state_dim
    payload = {
        "cache_format": CACHE_FORMAT,
        "cache_signature": signature,
        "schema": schema,
        "job_tag": "black_mage",
        "num_samples": 0,
        "num_actions": len(space.action_keys),
        "skill_feature_names": (),
        "action_keys": space.action_keys,
        "action_to_vocab_id": space.action_to_vocab_id,
        "action_is_gcd": space.action_is_gcd,
        "vocab_signature": tuple(SkillVocab.build_from_job_tag("black_mage")),
        "shard_size": 1,
        "shard_files": [],
        "history_markers": (),
        "history_bank": {
            "skill_ids": torch.zeros((1,), dtype=torch.int32),
            "skill_features": torch.zeros((1, 0)),
            "state_abs_values": torch.zeros((1, state_dim)),
            "state_delta_values": torch.zeros((1, state_dim)),
            "state_delta_reset_mask": torch.zeros((1, state_dim), dtype=torch.bool),
            "state_null_mask": torch.zeros((1, state_dim), dtype=torch.bool),
            "state_skill_state": torch.zeros((1, 6 * len(space.action_keys)), dtype=torch.float32),
            "action_keys": ("",),
            "skill_potencies": torch.zeros((1,)),
            "cumulative_dot_potencies": torch.zeros((1,)),
        },
    }
    monkeypatch.setattr(
        compiled_cache_module,
        "safe_torch_load",
        lambda *args, **kwargs: payload,
    )

    reader = load_compiled_cache(
        cache_path,
        source_path,
        signature=signature,
        expected_action_space=ActionSpace.from_job_tag("black_mage"),
        shard_cache=CompiledShardCache(),
    )

    assert reader is not None
    assert reader.num_samples == 0
    assert reader.history_bank["action_keys"] == ("",)

    dataset = TrainingDataset(
        [source_path], expected_action_space=space,
        context_capacity=1024,
        normalizer=normalizer,
        int_dtype=torch.int32, float_dtype=torch.float32,
        cache_dir=tmp_path, compiled_cache_shard_size=1,
    )
    assert len(dataset) == 0
    assert dataset.compiled_shard_indices() == ()
    assert _build_batch_sampler(dataset, batch_size=2, seed=42, shuffle=False) is None


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("null_anchor", [False, True])
def test_compiled_shard_requires_known_current_request_time(tmp_path, null_anchor, legacy):
    """真实分片的当前请求时间必须已知，否则读取阶段就拒绝重锚。"""
    torch = pytest.importorskip("torch")
    source = make_demo_pt(tmp_path, ["fire_iii"], fight_id="current_anchor")
    reader = make_dataset([source])._readers[0]
    shard_path = reader.shard_paths[0]
    shard = safe_torch_load(shard_path)
    mask = shard["columns"]["current_state_null_mask"][0]
    request_time_index = reader.schema.state_layout(reader.action_keys).request_time_index
    assert not mask[request_time_index]
    if legacy:
        shard = {"cache_format": CACHE_FORMAT, "samples": reader.decode_shard(shard, 0)}
        mask = shard["samples"][0]["current_state_null_mask"]
    if null_anchor:
        mask[request_time_index] = True
    torch.save(shard, shard_path)
    if null_anchor:
        with pytest.raises(ValueError, match="request_state.time_seconds must be known"):
            reader.sample(0)
    else:
        assert not reader.sample(0)["current_state_null_mask"][request_time_index]


@pytest.mark.parametrize("failure_stage", ["safe_torch_load", "CompiledCacheReader"])
def test_compiled_cache_reader_does_not_swallow_memory_error(tmp_path, monkeypatch, failure_stage):
    """反序列化和 reader 构造的内存错误都不能被误判为缓存损坏。"""
    pytest.importorskip("torch")
    import importlib

    compiled_cache_module = importlib.import_module("common.policy.data.cache.compiled_cache")
    cache_path = tmp_path / "manifest.pt"
    cache_path.write_bytes(b"manifest")
    space = ActionSpace.from_job_tag("black_mage")
    payload = {
        "cache_format": CACHE_FORMAT,
        "cache_signature": {},
        "job_tag": "black_mage",
        "action_keys": space.action_keys,
        "action_to_vocab_id": space.action_to_vocab_id,
        "action_is_gcd": space.action_is_gcd,
        "shard_files": [],
    }
    monkeypatch.setattr(
        compiled_cache_module,
        "safe_torch_load",
        lambda *args, **kwargs: payload,
    )

    error = MemoryError("simulated cache allocation failure")

    def raise_memory_error(*args, **kwargs):
        raise error

    monkeypatch.setattr(compiled_cache_module, failure_stage, raise_memory_error)

    with pytest.raises(MemoryError, match="simulated cache allocation failure") as caught:
        load_compiled_cache(
            cache_path,
            tmp_path / "source.json",
            signature={},
            expected_action_space=ActionSpace.from_job_tag("black_mage"),
            shard_cache=CompiledShardCache(),
        )
    assert caught.value is error


def test_compact_collator_deduplicates_copied_bank_by_explicit_id(tmp_path):
    pytest.importorskip("torch")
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


def test_training_dataloader_uses_shard_batch_sampler_after_precompile(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    first_pt = make_demo_pt(tmp_path, ["fire_iii", "fire_iv"], fight_id="loader_first")
    second_pt = make_demo_pt(tmp_path, ["fire_iii", "fire_iv"], fight_id="loader_second")
    config_path = enabled_black_mage_config(tmp_path)
    config = RunConfig(
        raw_data_dir=tmp_path,
        output_dir=tmp_path,
        job_tag="black_mage",
        batch_size=1,
        compiled_cache_shard_size=4,
        config_path=config_path,
    )
    precision = load_precision_config()
    cache_dir = tmp_path / "cache"
    for source_path in (first_pt, second_pt):
        from tests.training._common_fixtures import _TEST_TRAINING_PAYLOADS

        write_test_compiled_cache(
            source_path,
            _TEST_TRAINING_PAYLOADS[source_path.resolve()],
            cache_dir,
            {
                "normalizer": Normalizer(),
                "int_dtype": precision.resolve_int_dtype(),
                "float_dtype": precision.resolve_float_dtype(),
                "compiled_cache_shard_size": config.compiled_cache_shard_size,
            },
        )
    train_loader, val_loader, _, _ = build_dataloaders(
        [first_pt],
        config,
        validation_paths=[second_pt],
        int_dtype=precision.resolve_int_dtype(),
        float_dtype=precision.resolve_float_dtype(),
        cache_dir=cache_dir,
    )

    assert isinstance(train_loader.batch_sampler, WeightedShardBatchSampler)
    assert isinstance(val_loader.batch_sampler, ShardBatchSampler)
    assert all(reader.shard_size == config.compiled_cache_shard_size for reader in train_loader.dataset._readers)
    assert all(reader.shard_size == config.compiled_cache_shard_size for reader in val_loader.dataset._readers)
    assert next(iter(train_loader))["label_index"].shape == (1,)


def test_validation_selector_reads_real_compiled_pt_from_val_layout(tmp_path):
    """真实 manifest、签名和分片只会从指定阶段的 VAL 副本被选中。"""
    source = make_demo_pt(tmp_path, ["fire_iii", "fire_iv"], fight_id="val_fru")
    from tests.training._common_fixtures import _TEST_TRAINING_PAYLOADS

    validation = tmp_path / "annotated" / "VAL" / "FRU" / "val_fru.json.br"
    validation.parent.mkdir(parents=True)
    validation.write_text("{}", encoding="utf-8", newline="\n")
    cache_dir = tmp_path / ".cache"
    precision = load_precision_config()
    write_test_compiled_cache(
        validation, _TEST_TRAINING_PAYLOADS[source.resolve()], cache_dir,
        {"normalizer": Normalizer(),
         "int_dtype": precision.resolve_int_dtype(),
         "float_dtype": precision.resolve_float_dtype()},
    )
    assert select_prepared_validation_sources(
        cache_dir, data_dir=tmp_path / "annotated", max_files=1,
        job_tag="black_mage", int_dtype=precision.resolve_int_dtype(),
        float_dtype=precision.resolve_float_dtype(),
    ) == [validation]


def test_training_dataset_cache_loads_shards_lazily_with_global_bound(tmp_path):
    pytest.importorskip("torch")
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
    pytest.importorskip("torch")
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
    pytest.importorskip("torch")
    pt_path = make_demo_pt(tmp_path, ["fire_iii"], fight_id="ogcd_wait_demo")

    dataset = make_dataset([pt_path])
    sample = dataset[0]
    ogcd_wait_vocab_id = dataset.skill_vocab.lookup(0)

    assert ogcd_wait_vocab_id > 0
    assert "ogcd_wait" in sample["action_keys"]
    assert dataset.action_to_vocab_id[sample["action_keys"].index("ogcd_wait")] == ogcd_wait_vocab_id


def test_training_dataset_keeps_current_request_state_for_illegal_output_action(tmp_path):
    torch = pytest.importorskip("torch")
    pt_path = make_illegal_action_pt(tmp_path)

    dataset = make_dataset([pt_path], normalizer=Normalizer())
    sample = dataset[0]
    fire_iii_index = sample["action_keys"].index("fire_iii")
    null_mask = sample["current_state_null_mask"]
    values = sample["current_state_abs_values"]

    assert bool(sample["action_legal_mask"][fire_iii_index].item()) is False
    assert bool(null_mask.any().item()) is False
    assert torch.isfinite(values).all()


def test_training_collator_pads_history_and_scene_lengths(tmp_path):
    pytest.importorskip("torch")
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
    torch = pytest.importorskip("torch")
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
    torch = pytest.importorskip("torch")
    from training.loop.loss import compose_training_loss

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
    torch = pytest.importorskip("torch")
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
    torch = pytest.importorskip("torch")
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
    torch = pytest.importorskip("torch")
    from training.data.collator import _collate_quality_supervision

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
            samples, torch=torch, int_dtype=int_dtype, float_dtype=torch.float32,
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
    torch = pytest.importorskip("torch")
    from training.data.collator import _collate_quality_supervision

    samples = [{"quality_label_levels": torch.ones(shape, dtype=torch.int32), "metadata": {}}]
    with pytest.raises(RuntimeError, match="expand"):
        _collate_quality_supervision(
            samples, torch=torch, int_dtype=torch.int32, float_dtype=torch.float32,
        )


def test_quality_padding_preserves_all_empty_and_missing_labels():
    torch = pytest.importorskip("torch")
    from training.data.collator import _collate_quality_supervision

    batch = _collate_quality_supervision(
        [{"quality_label_levels": torch.empty((1, 0), dtype=torch.int64), "metadata": {}},
         {"metadata": {}}],
        torch=torch, int_dtype=torch.int32, float_dtype=torch.float32,
    )
    assert batch["quality_label_levels"].shape == batch["quality_label_mask"].shape == (2, 0)
    assert batch["quality_label_levels"].dtype == torch.int32
    assert batch["quality_label_mask"].dtype == torch.bool


def test_checkpoint_exposes_job_tag_at_top_level(tmp_path):
    from common.context.output import CANONICAL_CONTEXT_SCHEMA_VERSION
    from common.policy.data import DataSpec, ModelInputContract
    from common.policy.data.schema import TRAINING_SAMPLE_SCHEMA_VERSION, TrainingSchema
    from training.loop.checkpoint import _save_checkpoint

    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    config = RunConfig(
        raw_data_dir=tmp_path,
        output_dir=tmp_path,
        job_tag=None,
        model_variant="artzip",
    )
    data_spec = DataSpec(
        job_tag="black_mage",
        num_actions=1,
        state_dim=7,
        base_state_dim=1,
        scene_dim=0,
        skill_feature_dim=1,
        num_scene_types=0,
        action_keys=("fire",),
        action_to_vocab_id=(1,),
        action_is_gcd=(True,),
        skill_feature_names=("id",),
    )
    normalizer = Normalizer()
    normalizer.configure_job_resources("black_mage")
    normalizer = Normalizer.from_contract({
        **normalizer.normalization_contract, "skill_charge_limits": {"fire": 2},
    })
    input_contract = ModelInputContract.from_training(
        skill_vocab=SkillVocab.from_entries([(1001, 1)]),
        data_spec=data_spec,
        schema=TrainingSchema(
            serialization_format="test",
            sample_schema_version=TRAINING_SAMPLE_SCHEMA_VERSION,
            context_schema_version=CANONICAL_CONTEXT_SCHEMA_VERSION,
            scene_context_mode="absolute",
            scene_windows=(),
            state_groups=make_state_groups({"player_state": ("request_state.time_seconds",)}, ("fire",)),
            state_snapshots=("previous_action_after", "request_state"),
            skill_history_fields=("id",),
        ),
        normalizer=normalizer,
    )
    checkpoint_path = tmp_path / "checkpoint.pt"

    _save_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        1,
        config,
        data_spec,
        {},
        input_contract=input_contract,
    )
    payload = safe_torch_load(checkpoint_path)

    assert payload["job_tag"] == "black_mage"
    assert payload["model_variant"] == "artzip"
    assert payload["data_spec"]["job_tag"] == "black_mage"
