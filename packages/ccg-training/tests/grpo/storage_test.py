"""GRPO 轨迹落盘、读取与决策契约。"""

from __future__ import annotations

from dataclasses import replace

import pytest
from ccg_config.json import read_json
from ccg_config.versions import GRPO_ROLLOUT_FORMAT
from ccg_fixtures.grpo import make_decision, make_rollout_contract
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.serialization import safe_torch_load, write_pt
from ccg_training.grpo.storage import GrpoRolloutStore
from ccg_training.grpo.update import collate_grpo_decisions


def test_grpo_rollout_store_persists_and_streams_cpu_decisions(tmp_path):
    decision = make_decision(history_length=1, scene_length=2, action_index=1, dead_positions=(0, 1, 1))
    store = GrpoRolloutStore(tmp_path / "grpo", input_contract=make_rollout_contract(), iteration=1, run_id="test-run")

    entry = store.write_trajectory(
        scene_json_path=tmp_path / "scene.json",
        decisions=(decision,),
        pps=12.5,
        greedy_pps=10.0,
        reward=2.5,
    )
    store.set_advantages((1.25,))

    assert entry.path == (
        tmp_path / "grpo" / "test-run" / "iteration_001" / "trajectory_00000.pt"
    )
    assert entry.path.is_file()
    assert store.manifest_path.is_file()
    for record in (safe_torch_load(entry.path), read_json(store.manifest_path)["trajectories"][0]):
        assert record["pps"] == entry.pps == 12.5
        assert record["greedy_pps"] == entry.greedy_pps == 10.0
        assert record["reward"] == entry.reward == 2.5
    minibatches = list(store.iter_minibatches(1))
    assert len(minibatches) == 1
    loaded_decisions, loaded_advantages = minibatches[0]
    assert loaded_decisions[0].action_index == decision.action_index
    assert loaded_decisions[0].batch["scene_vectors"].device.type == "cpu"
    assert loaded_decisions[0].batch["history_dead_positions"].tolist() == [[0, 1, 1]]
    assert loaded_decisions[0].batch["history_dead_mask"].tolist() == [[True, True, True]]
    assert loaded_advantages.tolist() == [1.25]


def test_grpo_rollout_store_rejects_previous_input_format(tmp_path):
    """旧轨迹必须在读取入口拒绝，不能继续更新策略。"""
    store = GrpoRolloutStore(tmp_path / "grpo", input_contract=make_rollout_contract(), iteration=1, run_id="old-format")
    entry = store.write_trajectory(
        scene_json_path=tmp_path / "scene.json", decisions=(make_decision(history_length=0, scene_length=0, action_index=0),),
        pps=1.0, greedy_pps=1.0, reward=0.0,
    )
    store.set_advantages((1.0,))
    write_pt(entry.path, {"format": GRPO_ROLLOUT_FORMAT - 1, "decisions": []})
    with pytest.raises(ValueError, match="unsupported GRPO trajectory format"):
        list(store.iter_minibatches(1))


@pytest.mark.parametrize("field", ["history_state_reset_mask", "current_state_reset_mask"])
def test_grpo_store_rejects_incomplete_anchored_input_before_write(tmp_path, field):
    decision = make_decision(history_length=1, scene_length=1, action_index=0)
    decision.batch.pop(field)
    store = GrpoRolloutStore(tmp_path / "grpo", input_contract=make_rollout_contract(), iteration=1, run_id="missing")
    with pytest.raises(ValueError, match="state_reset_mask"):
        store.write_trajectory(scene_json_path=tmp_path / "scene.json", decisions=(decision,),
                               pps=1.0, greedy_pps=0.0, reward=1.0)
    assert not store.entries


@pytest.mark.parametrize("positions", [(-1,), (2,), (1, 0)])
def test_grpo_store_rejects_invalid_dead_boundaries_before_write(tmp_path, positions):
    decision = make_decision(history_length=1, scene_length=0, action_index=0, dead_positions=positions)
    store = GrpoRolloutStore(tmp_path / "grpo", input_contract=make_rollout_contract(), iteration=1, run_id="dead")
    with pytest.raises(ValueError, match="history_dead_positions"):
        store.write_trajectory(scene_json_path=tmp_path / "scene.json", decisions=(decision,),
                               pps=1.0, greedy_pps=0.0, reward=1.0)
    assert not store.entries


@pytest.mark.parametrize("field", ["history_dead_positions", "history_dead_mask"])
def test_grpo_store_rejects_missing_dead_input_before_write(tmp_path, field):
    decision = make_decision(history_length=0, scene_length=0, action_index=0)
    decision.batch.pop(field)
    store = GrpoRolloutStore(tmp_path / "grpo", input_contract=make_rollout_contract(), iteration=1, run_id="dead")
    with pytest.raises(ValueError, match=field):
        store.write_trajectory(scene_json_path=tmp_path / "scene.json", decisions=(decision,),
                               pps=1.0, greedy_pps=0.0, reward=1.0)
    assert not store.entries


@pytest.mark.parametrize("raw_field", ("current_state_abs_values", "scene_abs_values", "history_state_delta_reset_mask", "history_bank_skill_ids"))
def test_grpo_store_rejects_raw_states_before_write(tmp_path, raw_field):
    decision = make_decision(history_length=1, scene_length=1, action_index=0)
    decision.batch[raw_field] = torch.zeros((1, 3))
    store = GrpoRolloutStore(tmp_path / "grpo", input_contract=make_rollout_contract(), iteration=1, run_id="raw")
    with pytest.raises(ValueError, match="not raw context"):
        store.write_trajectory(scene_json_path=tmp_path / "scene.json", decisions=(decision,),
                               pps=1.0, greedy_pps=0.0, reward=1.0)
    assert not store.entries


@pytest.mark.parametrize("metadata,error", [
    ({}, "anchored context metadata"),
    ({"history_cursor": True}, "nonnegative integer"),
    ({"history_cursor": -1}, "nonnegative integer"),
    ({"history_cursor": 1.0}, "nonnegative integer"),
    ({"history_cursor": 0}, "smaller than encoded history"),
    ({"history_cursor": 1, "history_window_length": 1}, "anchored context metadata"),
])
def test_grpo_store_validates_independent_window_metadata(tmp_path, metadata, error):
    decision = replace(make_decision(history_length=1, scene_length=1, action_index=0),
                       context_metadata=metadata)
    store = GrpoRolloutStore(tmp_path / "grpo", input_contract=make_rollout_contract(), iteration=1, run_id="metadata")
    with pytest.raises(ValueError, match=error):
        store.write_trajectory(scene_json_path=tmp_path / "scene.json", decisions=(decision,),
                               pps=1.0, greedy_pps=0.0, reward=1.0)
    assert not store.entries


def test_grpo_cursor_roundtrips_after_history_reset_without_entering_model_batch(tmp_path):
    decision = replace(make_decision(history_length=8, scene_length=1, action_index=0),
                       context_metadata={"history_cursor": 301})
    store = GrpoRolloutStore(tmp_path / "grpo", input_contract=make_rollout_contract(), iteration=1, run_id="reset")
    entry = store.write_trajectory(scene_json_path=tmp_path / "scene.json", decisions=(decision,),
                                   pps=1.0, greedy_pps=0.0, reward=1.0)
    store.set_advantages((1.0,))
    payload = safe_torch_load(entry.path)
    assert payload["decisions"][0]["context_metadata"] == {"history_cursor": 301}
    loaded, _ = next(store.iter_minibatches(1))
    assert loaded[0].context_metadata == {"history_cursor": 301}
    batch = collate_grpo_decisions(loaded)
    assert int(batch["history_mask"].sum()) == 8
    assert not {"history_cursor", "history_window_start", "history_window_length"} & batch.keys()
    # 磁盘读者与写者使用同一元数据校验，不能绕过完整游标约束。
    payload["decisions"][0]["context_metadata"]["history_cursor"] = 7
    write_pt(entry.path, payload)
    with pytest.raises(ValueError, match="smaller than encoded history"):
        list(store.iter_minibatches(1))


def test_grpo_store_rejects_window_metadata_inside_model_batch(tmp_path):
    decision = make_decision(history_length=1, scene_length=1, action_index=0)
    decision.batch["history_cursor"] = torch.tensor([1], dtype=torch.long)
    store = GrpoRolloutStore(tmp_path / "grpo", input_contract=make_rollout_contract(), iteration=1, run_id="mixed")
    with pytest.raises(ValueError, match="outside the model batch"):
        store.write_trajectory(scene_json_path=tmp_path / "scene.json", decisions=(decision,),
                               pps=1.0, greedy_pps=0.0, reward=1.0)


@pytest.mark.parametrize("location", ["batch", "decision", "contract"])
def test_grpo_store_rejects_same_width_action_order_drift_on_read(tmp_path, location):
    contract = make_rollout_contract()
    store = GrpoRolloutStore(tmp_path, iteration=1, input_contract=contract)
    decision = make_decision(history_length=1, scene_length=1, action_index=0)
    entry = store.write_trajectory(scene_json_path=tmp_path / "scene.json", decisions=(decision,),
                                   pps=1, greedy_pps=0, reward=1)
    payload = safe_torch_load(entry.path)
    if location == "batch":
        keys = payload["decisions"][0]["batch"]["action_keys"][0]
    elif location == "decision":
        keys = payload["decisions"][0]["action_keys"]
    else:
        data = payload["model_input_contract"]["data_spec"]
        keys = list(data["action_keys"])
        data["action_keys"] = keys
    keys[0], keys[1] = keys[1], keys[0]
    write_pt(entry.path, payload)
    with pytest.raises(ValueError, match="order"):
        store._load_decisions(entry)


def test_grpo_store_validates_base_masks_and_binary_availability_before_write(tmp_path):
    contract = make_rollout_contract()
    store = GrpoRolloutStore(tmp_path, iteration=1, input_contract=contract)
    decision = make_decision(history_length=1, scene_length=1, action_index=0)
    assert decision.batch["current_state_vectors"].shape[-1] == 21
    assert decision.batch["current_state_null_mask"].shape[-1] == 3
    decision.batch["current_state_vectors"][0, 4:6] = torch.tensor([.5, .25])
    decision.batch["current_state_vectors"][0, 3] = .5
    with pytest.raises(ValueError, match="availability|binary"):
        store.write_trajectory(scene_json_path=tmp_path / "scene.json", decisions=(decision,),
                               pps=1, greedy_pps=0, reward=1)
    assert not store.entries
    decision.batch["current_state_vectors"][0, 3] = 1
    store.write_trajectory(scene_json_path=tmp_path / "scene.json", decisions=(decision,),
                           pps=1, greedy_pps=0, reward=1)
    assert len(store.entries) == 1
    decision.batch["action_keys"][0].reverse()
    with pytest.raises(ValueError, match="action order"):
        store.write_trajectory(scene_json_path=tmp_path / "scene.json", decisions=(decision,),
                               pps=1, greedy_pps=0, reward=1)
