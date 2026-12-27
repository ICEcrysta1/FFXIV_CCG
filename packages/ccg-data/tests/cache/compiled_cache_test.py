"""训练缓存签名、清单校验与分片读取。"""

from __future__ import annotations

from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
from ccg_config.json import write_json
from ccg_config.json_br import write_json_br
from ccg_config.versions import (
    CACHE_FORMAT,
)
from ccg_contracts.action_space import ActionSpace
from ccg_contracts.data_spec import DataSpec
from ccg_contracts.schema import TrainingSchema
from ccg_contracts.skill_vocab import SkillVocab
from ccg_data.cache.compiled_cache import (
    CompiledShardCache,
    build_cache_signature,
    cache_path_for_source,
    load_compiled_cache,
)
from ccg_data.collator import TrainingCollator
from ccg_data.dataset import TrainingDataset
from ccg_data.encoding.normalizer import Normalizer
from ccg_data.sampler import WindowBatchSampler
from ccg_fixtures import scene_cache as fixtures
from ccg_fixtures.model import (
    make_data_spec,
    make_input_contract,
    make_state_groups,
)
from ccg_fixtures.training_cache import make_dataset, make_demo_pt
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.serialization import safe_torch_load, write_pt
from ccg_runtime.data.layout import map_dataset_output_path

scene_cache = fixtures.scene_cache


def test_compiled_history_and_current_state_use_compact_state_contract(tmp_path):
    """真实 Rust 转换生成的当前请求与完整历史 bank 必须同时采用新输入维度。"""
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

    source_path = make_demo_pt(tmp_path, ["fire_iii", "fire_iv"], fight_id="old_progress_cache")
    cache_path = cache_path_for_source(tmp_path / ".cache", source_path)
    payload = safe_torch_load(cache_path)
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
        group = payload["schema"]["state_groups"][0]
        group["feature_keys"] = tuple(
            "request_state.mp_ratio" if key == "request_state.mp" else key
            for key in group["feature_keys"]
        )
    else:
        # 即使格式和签名冒用新版，旧技能时间列仍必须明确拒绝。
        payload["skill_feature_names"] = (*payload["skill_feature_names"], "time_seconds")
        bank = payload["history_bank"]
        bank["skill_features"] = torch.cat((bank["skill_features"], bank["skill_features"][:, :1]), dim=1)
    write_pt(cache_path, payload)

    assert load_compiled_cache(
        cache_path, signature=signature, shard_cache=CompiledShardCache(),
        expected_action_space=ActionSpace.from_job_tag("black_mage"),
    ) is None


def test_compiled_cache_manifest_uses_mmap_for_history_bank(tmp_path, monkeypatch):
    pt_path = make_demo_pt(tmp_path, ["fire_iii", "fire_iv"], fight_id="manifest_mmap_demo")
    cache_dir = tmp_path / "cache"
    make_dataset([pt_path], cache_dir=cache_dir)

    import importlib

    compiled_cache_module = importlib.import_module("ccg_data.cache.compiled_cache")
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
        "missing_shard",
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
    import importlib

    compiled_cache_module = importlib.import_module("ccg_data.cache.compiled_cache")
    cache_path = tmp_path / "corrupt.compiled.pt"
    cache_path.write_bytes(b"corrupt manifest")
    payload_num_samples = 2
    shard = tmp_path / "shard.pt"
    shard.touch()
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
        "schema": asdict(schema),
        "job_tag": "black_mage",
        "num_samples": payload_num_samples,
        "num_actions": len(space.action_keys),
        "skill_feature_names": ("potency",),
        "action_keys": space.action_keys,
        "action_to_vocab_id": space.action_to_vocab_id,
        "action_is_gcd": space.action_is_gcd,
        "shard_size": float("inf") if corruption == "overflow_shard_size" else 2,
        "shard_files": [] if corruption == "missing_shard" else [shard.name],
        "timeline": {"base_gcd": 2.5, "scene": torch.empty(0, 0, dtype=torch.float64)},
        "history_bank": history_bank,
        "history_markers": (),
    }
    if corruption == "missing_history_bank":
        payload.pop("history_bank")
    elif corruption == "overflow_num_samples":
        payload["num_samples"] = float("inf")
    elif corruption == "previous_sample_schema":
        payload["schema"]["sample_schema_version"] -= 1
    elif corruption == "previous_context_schema":
        payload["schema"]["context_schema_version"] -= 1
    elif corruption == "removed_skill_field":
        payload["schema"]["skill_history_fields"] = ("potency", "time_seconds")
    monkeypatch.setattr(
        compiled_cache_module,
        "safe_torch_load",
        lambda *args, **kwargs: payload,
    )

    reader = load_compiled_cache(
        cache_path,
        signature={},
        expected_action_space=ActionSpace.from_job_tag("black_mage"),
        shard_cache=CompiledShardCache(),
    )
    assert (reader is not None) is (corruption == "none")


@pytest.mark.parametrize("scene_case", ["empty", "missing_values", "missing_types"])
def test_compiled_scene_reader_keeps_empty_scenes_and_rejects_missing_fields(tmp_path, scene_case):
    """空场景保留宽度和请求 dtype；缺字段必须在读取 shard 时拒绝。"""

    source_path = make_demo_pt(tmp_path, ["fire_iii"], fight_id="scene_reader_boundary")
    dataset = make_dataset([source_path])
    reader = dataset._readers[0]
    shard_path = reader.shard_paths[0]
    payload = safe_torch_load(shard_path)
    if scene_case == "empty":
        payload["scene_vectors"] = torch.empty((0, dataset.scene_dim), dtype=torch.float32)
        payload["scene_types"] = torch.empty((0,), dtype=torch.int32)
    else:
        payload.pop("scene_vectors" if scene_case == "missing_values" else "scene_types")
    write_pt(shard_path, payload)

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
    import importlib

    compiled_cache_module = importlib.import_module("ccg_data.cache.compiled_cache")
    source_path = tmp_path / "source.json"
    write_json(source_path, {})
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
        "schema": asdict(schema),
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
        "timeline": {"base_gcd": 2.5, "scene": torch.empty(0, 0, dtype=torch.float64)},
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
    with pytest.raises(ValueError, match="no supervision windows"):
        WindowBatchSampler(dataset.supervision_windows(), batch_size=2, seed=42)


@pytest.mark.parametrize("null_anchor", [False, True])
def test_compiled_shard_requires_known_current_request_time(tmp_path, null_anchor):
    """真实分片的当前请求时间必须已知，否则读取阶段就拒绝重锚。"""
    source = make_demo_pt(tmp_path, ["fire_iii"], fight_id="current_anchor")
    reader = make_dataset([source])._readers[0]
    shard_path = reader.shard_paths[0]
    shard = safe_torch_load(shard_path)
    mask = shard["columns"]["current_state_null_mask"][0]
    request_time_index = reader.schema.state_layout(reader.action_keys).request_time_index
    assert not mask[request_time_index]
    if null_anchor:
        mask[request_time_index] = True
    write_pt(shard_path, shard)
    if null_anchor:
        with pytest.raises(ValueError, match="request_state.time_seconds must be known"):
            reader.sample(0)
    else:
        assert not reader.sample(0)["current_state_null_mask"][request_time_index]


@pytest.mark.parametrize("failure_stage", ["safe_torch_load", "CompiledCacheReader"])
def test_compiled_cache_reader_does_not_swallow_memory_error(tmp_path, monkeypatch, failure_stage):
    """反序列化和 reader 构造的内存错误都不能被误判为缓存损坏。"""
    import importlib

    compiled_cache_module = importlib.import_module("ccg_data.cache.compiled_cache")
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
            signature={},
            expected_action_space=ActionSpace.from_job_tag("black_mage"),
            shard_cache=CompiledShardCache(),
        )
    assert caught.value is error


@pytest.mark.parametrize("drift", ["enabled", "kind", "order", "mapping"])
def test_cache_uses_caller_action_contract_when_current_configuration_changes(tmp_path, monkeypatch, drift):
    import ccg_data.cache.compiled_cache as cache_module

    space = ActionSpace.from_job_tag("black_mage")
    path = tmp_path / "manifest.pt"
    path.write_bytes(b"placeholder")
    # 先提供有效 manifest；随后只改变当前配置，保留模型保存的 DataSpec。
    spec = DataSpec("black_mage", len(space.action_keys), 1 + 6 * len(space.action_keys), 1, 0, 0, 0,
                    space.action_keys, (), space.action_to_vocab_id, space.action_is_gcd)
    schema = TrainingSchema(
        scene_context_mode="absolute", scene_windows=(),
        state_groups=make_state_groups({"player_state": ("request_state.time_seconds",)}, space.action_keys), state_snapshots=("previous_action_after", "request_state"), skill_history_fields=(),
    )
    payload = {
        "cache_format": CACHE_FORMAT, "cache_signature": {}, "schema": asdict(schema),
        "job_tag": "black_mage", "num_samples": 0, "num_actions": len(space.action_keys),
        "skill_feature_names": (), "action_keys": space.action_keys,
        "action_to_vocab_id": space.action_to_vocab_id, "action_is_gcd": space.action_is_gcd, "vocab_signature": ((0, 1),),
        "shard_size": 1, "shard_files": [], "history_markers": (),
        "timeline": {"base_gcd": 2.5, "scene": torch.empty(0, 0, dtype=torch.float64)},
        "history_bank": {"skill_ids": torch.zeros(1, dtype=torch.long), "skill_features": torch.zeros(1, 0),
                         "state_abs_values": torch.zeros(1, 1), "state_delta_values": torch.zeros(1, 1),
                         "state_null_mask": torch.zeros(1, 1, dtype=torch.bool), "state_delta_reset_mask": torch.zeros(1, 1, dtype=torch.bool),
                         "state_skill_state": torch.zeros(1, 6 * len(space.action_keys), dtype=torch.float32),
                         "action_keys": ("",), "skill_potencies": torch.zeros(1), "cumulative_dot_potencies": torch.zeros(1)},
    }
    monkeypatch.setattr(cache_module, "safe_torch_load", lambda *_args, **_kwargs: payload)
    def load(expected):
        return load_compiled_cache(
            path, signature={}, shard_cache=CompiledShardCache(),
            expected_action_space=expected,
        )

    assert load(space) is not None
    if drift == "enabled":
        changed = ActionSpace(space.action_keys[1:], space.action_to_vocab_id[1:], space.action_is_gcd[1:])
    elif drift == "kind":
        changed = replace(space, action_is_gcd=(not space.action_is_gcd[0], *space.action_is_gcd[1:]))
    elif drift == "order":
        changed = ActionSpace(space.action_keys[::-1], space.action_to_vocab_id[::-1], space.action_is_gcd[::-1])
    else:
        changed = replace(space, action_to_vocab_id=space.action_to_vocab_id[::-1])
    monkeypatch.setattr(ActionSpace, "from_job_tag", lambda _job: changed)
    # 新训练使用当前动作配置时仍拒绝漂移；模型恢复则继续使用保存的契约。
    assert load(ActionSpace.from_job_tag("black_mage")) is None
    assert load(ActionSpace.from_data_spec(spec)) is not None
    monkeypatch.setattr(ActionSpace, "from_job_tag", lambda _job: pytest.fail("通用 loader 不应读取 YAML"))
    assert load(ActionSpace.from_data_spec(spec)) is not None


def test_cache_signature_requires_normalizer_public_contract(tmp_path):
    source = tmp_path / "fight.json.br"
    write_json_br(source, {})
    args = {"int_dtype": "int32", "float_dtype": "float32"}
    normalizer = Normalizer()
    assert build_cache_signature(source, normalizer=normalizer, **args)["normalizer"] == normalizer.cache_signature
    with pytest.raises(AttributeError, match="cache_signature"):
        build_cache_signature(source, normalizer=SimpleNamespace(_config={}), **args)


def test_validation_layout_maps_raw_to_cache(tmp_path):
    source = tmp_path / "raw" / "VAL" / "FRU" / "fight.json.br"
    compiled = cache_path_for_source(tmp_path / ".cache", source)
    mapped = map_dataset_output_path(source, output_root=tmp_path / ".cache")
    assert mapped == tmp_path / ".cache" / "VAL" / "FRU" / "fight.json.br"
    assert compiled.parent == tmp_path / ".cache" / "VAL" / "FRU"


def test_compiled_cache_uses_only_source_layout_and_name(tmp_path):
    paths = [
        tmp_path / "raw/FRU/00-10/fight.json.br",
        tmp_path / "raw/FRU/90-100/fight.json.br",
        tmp_path / "other_job/raw/FRU/00-10/fight.json.br",
    ]
    outputs = [cache_path_for_source(tmp_path / ".cache", source) for source in paths]
    assert outputs[0].parent == outputs[2].parent == tmp_path / ".cache/FRU/00-10"
    assert outputs[1].parent == tmp_path / ".cache/FRU/90-100"
    assert {output.name for output in outputs} == {"fight.compiled.pt"}


def test_moved_caches_keep_same_name_sources_separate_in_batch(tmp_path):
    samples = []
    for i, actions in enumerate((["fire_iii", "fire_iv"], ["blizzard_iii", "blizzard_iv"])):
        root = tmp_path / str(i)
        source = make_demo_pt(root, actions, fight_id="same")
        cache = (root / ".cache").rename(root / "moved")
        if i:
            moved = tmp_path / "another" / "raw"
            moved.parent.mkdir()
            source = source.parent.rename(moved) / source.name
        manifest = cache_path_for_source(cache, source)
        payload = safe_torch_load(manifest)
        assert {"source_path", "history_bank_id"}.isdisjoint(payload)
        assert payload["shard_files"] == [f"{manifest.stem}.shard-00000.pt"]
        dataset = TrainingDataset(
            [source], expected_action_space=ActionSpace.from_job_tag("black_mage"),
            normalizer=Normalizer(), job_tag="black_mage", context_capacity=64,
            int_dtype=torch.int32, float_dtype=torch.float32, cache_dir=cache,
        )
        samples.append(dataset[1])
    batch = TrainingCollator()(samples)
    assert batch["label_action_key"] == ["fire_iv", "blizzard_iv"]
    assert batch["history_ends"][1] > batch["history_ends"][0]


@pytest.mark.parametrize("saved", [None, {"movement": {"speed": 0.5}}])
def test_compiled_cache_compares_caller_config_map_without_reading_yaml(scene_cache, saved):
    _, cache_dir, create = scene_cache
    source = create("FRU/90-100/config.json.br")
    artifact = cache_path_for_source(cache_dir, source)
    payload = safe_torch_load(artifact)
    if saved is not None:
        payload["config_dependencies"] = saved
    else:
        payload.pop("config_dependencies", None)
    write_pt(artifact, payload)
    args = {"signature": payload["cache_signature"], "expected_action_space": ActionSpace.from_job_tag("black_mage"),
                "shard_cache": CompiledShardCache(1)}
    assert load_compiled_cache(artifact, **args) is not None
    current = {"movement": {"speed": 0.5}}
    matched = load_compiled_cache(artifact, expected_config=current, **args)
    assert (matched is not None) == (saved is not None)
    assert load_compiled_cache(artifact, expected_config={"movement": {"speed": 0.6}}, **args) is None
