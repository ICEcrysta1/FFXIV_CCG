"""Rust 状态机进程内适配器、队列生命周期及观测隔离测试。"""

from __future__ import annotations

import gc
import json
import pickle
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import ModuleType

import pytest
from ccg_config.versions import (
    CANONICAL_CONTEXT_SCHEMA_VERSION,
    SIDECAR_CONTRACT_VERSION,
)
from ccg_contracts.output import build_output_context_schema_metadata
from ccg_fflogs_convert.training.replay_samples import build_training_samples
from ccg_fixtures.scene import (
    build_test_scene_context,
    require_inprocess_backend,
    targetable_window_token,
)
from ccg_runtime.engine import backend as backend_module
from ccg_runtime.engine.backend import MAX_QUEUE_CAPACITY, InProcessEngine


@pytest.fixture
def require_engine():
    require_inprocess_backend()


def test_inprocess_backend_submit_rejects_illegal_cooldown_action(cs_backend):
    """进程内状态机在动作产生任何状态变更前拒绝尚未转好的 oGCD。"""
    first = cs_backend.submit_action(0.0, "lucid_dreaming")
    assert first.accepted
    cs_backend.advance_to(21.0)

    before = cs_backend.observe_at(21.0, format="seconds").context
    rejected = cs_backend.submit_action(21.0, "lucid_dreaming")
    after = cs_backend.observe_at(21.0, format="seconds").context

    assert not rejected.accepted
    assert rejected.reason == "cooldown_locked"
    assert after == before


@pytest.mark.parametrize("skill_key", ["despair", "flare"])
@pytest.mark.parametrize("astral_fire", [1, 3])
@pytest.mark.parametrize(("mp", "accepted"), [(799, False), (800, True)])
def test_black_mage_full_mp_spenders_share_800_mp_boundary(cs_backend, skill_key, astral_fire, mp, accepted):
    """通过正式复活和转姿态建立精确 MP 边界，不扩展生产队列 API。"""
    # AF1 路径先转冰，让一次自然回蓝补回 200 MP，再转回火。
    initial_mp = mp + (1800 if astral_fire == 1 else 2000)
    cs_backend.apply_external_events([
        {"timestamp": 0.0, "event_kind": "player_death"},
        {"timestamp": 0.0, "event_kind": "player_revived", "mp": initial_mp},
    ])
    assert cs_backend.submit_action(0.0, "fire_iii", actual_cast_seconds=0.0).accepted
    if astral_fire == 1:
        assert cs_backend.submit_action(0.0, "transpose").accepted
        assert cs_backend.submit_action(5.0, "transpose").accepted
    timestamp = 5.0 if astral_fire == 1 else 2.5
    before = cs_backend.observe_at(timestamp, format="seconds").context
    assert before["mp"] == mp
    assert before["astral_fire"] == astral_fire
    history_count = cs_backend.statistics()["action_history_count"]
    validation = cs_backend.validate_at(timestamp, skill_key)
    assert validation.legal is accepted
    context = cs_backend.observe_at(timestamp, format="vector").context
    assert context["action_legal_mask"][context["action_keys"].index(skill_key)] is accepted
    submitted = cs_backend.submit_action(timestamp, skill_key)
    assert submitted.accepted is accepted
    assert not submitted.queued
    if accepted:
        assert cs_backend.observe_at(submitted.effect_timestamp, format="seconds").context["mp"] == 0
    else:
        assert validation.reason == "not_enough_mp"
        assert submitted.reason == "not_enough_mp"
        assert cs_backend.observe_at(timestamp, format="seconds").context["mp"] == mp
        assert cs_backend.statistics()["action_history_count"] == history_count


def test_inprocess_backend_accepts_observed_cast_duration_override(cs_backend):
    """日志缺少 begincast 时，转换层提供的实际读条时长应覆盖默认技能表读条。"""
    result = cs_backend.submit_action(
        0.0,
        "fire_iii",
        actual_cast_seconds=0.0,
    )

    assert result.accepted
    assert result.effect_timestamp == 0.0
    state = cs_backend.observe_at(0.0, format="seconds").context
    assert state["gcd_remaining_seconds"] == 2.5


def test_decision_observation_matches_full_timing_and_settled_potency(cs_backend):
    submitted = cs_backend.submit_action(0.0, "fire_iii")
    assert submitted.accepted and submitted.effect_timestamp > 0.0
    for at in (0.0, submitted.effect_timestamp):
        compact = cs_backend.observe_decision_at(at)
        full = cs_backend.observe_at(at)
        assert compact.timestamp == full.timestamp
        assert compact.next_scheduled_event_time == full.next_scheduled_event_time
        for key in ("gcd_remaining_seconds", "cast_remaining_seconds", "weave_window_seconds"):
            assert getattr(compact, key) == full.context[key]
        metrics = full.context["execution_metrics"]
        assert compact.total_potency == metrics["cumulative_potency"] + metrics["cumulative_dot_potency"]
    assert compact.total_potency > 0.0


def test_inprocess_backend_never_launches_a_host_process(monkeypatch):
    """进程内状态机首次装载原生扩展也不得启动子进程。"""
    require_inprocess_backend()

    def reject_process(*_args, **_kwargs):
        pytest.fail("InProcessBackend must not launch a subprocess")

    monkeypatch.setattr(subprocess, "Popen", reject_process)
    with InProcessEngine("black_mage") as engine, engine.create_backend(max_history=None) as backend:
        assert backend.validate_at(0.0, "fire_iii").legal


def test_inprocess_backend_returns_native_python_context():
    """观测结果由原生扩展直接转换为 Python 原生容器。"""
    require_inprocess_backend()
    with InProcessEngine("black_mage") as engine, engine.create_backend(actual_base_gcd=2.46, max_history=32) as backend:
        observation = backend.observe_at(
            0.0,
            format="vector",
        )

    def assert_native_python_tree(value):
        if type(value) is dict:
            for key, item in value.items():
                assert type(key) is str
                assert_native_python_tree(item)
        elif type(value) is list:
            for item in value:
                assert_native_python_tree(item)
        else:
            assert value is None or type(value) in (str, int, float, bool)

    assert_native_python_tree(observation.context)
    context = observation.context
    assert isinstance(context, dict)
    assert isinstance(context["skill_history_context"], list)
    assert isinstance(context["state_history_context"]["tokens"], list)
    assert isinstance(context["action_keys"], list)
    assert len(context["current_state_context"]["tokens"]) == 1
    assert len(context["action_keys"]) == len(context["action_legal_mask"])


@pytest.mark.parametrize(
    ("job_tag", "action_key"),
    [("black_mage", "fire_iii"), ("machinist", "heated_split_shot")],
)
def test_model_vectors_exclude_scheduling_and_weave_fields(job_tag, action_key):
    """两个职业的模型不读取调度计时；运行时仍可使用完整秒制观测。"""
    require_inprocess_backend()
    with InProcessEngine(job_tag) as engine, engine.create_backend(fight_remaining=60.0, max_history=32) as backend:
        assert backend.submit_action(0.0, action_key).accepted
        backend.advance_to(4.0)
        scalar = backend.observe_at(4.0, format="seconds").context
        canonical = backend.observe_at(4.0, format="vector").context

    assert scalar["gcd_index"] == 1
    assert scalar["fight_remaining_seconds"] == pytest.approx(56.0)
    assert "gcd_remaining_seconds" in scalar
    assert "weave_window_seconds" in scalar
    removed_fields = {
        "gcd_index", "fight_remaining_seconds", "gcd_remaining_gcds",
        "weave_window_gcds", "ogcd_window_gcds", "downtime_remaining_gcds",
        "gcd_remaining_seconds", "weave_window_seconds", "ogcd_window_seconds",
        "next_untargetable_in_gcds", "remaining_gcds",
        "ogcds_weaved", "max_ogcd_per_window", "mp_ratio",
    }
    for context_key in ("state_history_context", "current_state_context"):
        keys = canonical[context_key]["player_state_feature_keys"]
        assert len(keys) == 16
        all_keys = [
            feature_key
            for group_key, feature_keys in canonical[context_key].items()
            if group_key.endswith("_feature_keys")
            for feature_key in feature_keys
        ]
        assert not any(
            key.rsplit(".", 1)[-1] in removed_fields or key.endswith("_gcds")
            or key.startswith("consumed.") or ".manaward." in key or ".surecast." in key
            for key in all_keys
        )
        assert "previous_action_after.current_gcd_seconds" in keys
        assert "request_state.downtime_remaining_seconds" in keys
    for context_key in ("skill_history_context",):
        assert canonical[context_key]
        assert all("gcd_index" not in token for token in canonical[context_key])


def test_compact_model_state_keeps_runtime_ogcd_limit(cs_backend):
    """模型不读取 weave 计数时，真实状态机仍在 GCD 窗口内限制并在边界恢复 oGCD。"""
    assert cs_backend.submit_action(0.0, "fire_iii", actual_cast_seconds=0.0).accepted
    for timestamp, action in ((0.1, "triplecast"), (0.2, "amplifier"), (0.3, "swiftcast")):
        assert cs_backend.submit_action(timestamp, action).accepted

    context = cs_backend.observe_at(0.4, format="vector").context
    index = context["action_keys"].index("lucid_dreaming")
    assert not context["action_legal_mask"][index]
    validation = cs_backend.validate_at(0.4, "lucid_dreaming")
    assert not validation.legal
    assert validation.reason == "ogcd_limit"
    rejected = cs_backend.submit_action(0.4, "lucid_dreaming")
    assert not rejected.accepted
    assert rejected.reason == "ogcd_limit"

    assert cs_backend.validate_at(2.5, "lucid_dreaming").legal
    assert cs_backend.submit_action(2.5, "lucid_dreaming").accepted


def test_current_state_packet_uses_one_real_snapshot_and_fixed_action_space(cs_backend):
    """动作合法性只读当前真实状态。"""
    assert cs_backend.submit_action(0.0, "fire_iii").accepted
    immediate = cs_backend.observe_at(0.0, format="vector").context
    assert "candidate_skill_context" not in immediate
    assert "candidate_state_context" not in immediate
    assert immediate["schema_version"] == CANONICAL_CONTEXT_SCHEMA_VERSION
    assert immediate["skill_history_context"] == []
    keys = immediate["action_keys"]
    assert keys == sorted(keys)
    assert "ogcd_wait" in keys
    assert len(keys) == len(set(keys))
    assert len(keys) == len(immediate["action_values"]) == len(immediate["action_legal_mask"])
    current = immediate["current_state_context"]
    assert len(current["tokens"]) == 1
    for group, values in current["tokens"][0].items():
        assert values[:len(values) // 2] == values[len(values) // 2:]
        assert current[f"{group}_feature_keys"] == immediate["state_history_context"][f"{group}_feature_keys"]
    metadata = build_output_context_schema_metadata(immediate)
    assert metadata["current_state_context_key"] == "current_state_context"
    assert metadata["current_state_feature_keys"] == metadata["state_history_feature_keys"]
    assert cs_backend.observe_at(0.0, format="seconds").context["time_seconds"] == 0.0


@pytest.mark.parametrize("max_history", [None, 1])
def test_bridge_history_cursor_counts_real_and_wait_without_observation_mutation(max_history):
    """桥接输出保留累计游标；留存裁剪、重复观测及重置不混淆历史行数。"""
    require_inprocess_backend()
    with InProcessEngine("black_mage") as engine, engine.create_backend(max_history=max_history) as backend:
        def observe(timestamp):
            return backend.observe_at(timestamp, format="vector").context

        assert observe(0.0)["history_cursor"] == 0
        assert backend.submit_action(0.0, "fire_iii", actual_cast_seconds=0.0).accepted
        assert observe(0.0)["history_cursor"] == 1
        assert observe(0.1)["history_cursor"] == 1
        backend.record_policy_action(0.1, "ogcd_wait")
        waiting = observe(0.1)
        assert waiting["history_cursor"] == 2
        assert observe(0.1) == waiting
        assert backend.submit_action(0.1, "lucid_dreaming").accepted
        canonical = observe(0.1)
        assert type(canonical["history_cursor"]) is int
        assert canonical["history_cursor"] == 3
        assert len(canonical["skill_history_context"]) == (3 if max_history is None else 1)
        assert len(canonical["state_history_context"]["tokens"]) == len(canonical["skill_history_context"])
        assert observe(0.1) == canonical
        backend.init(initial_timestamp=0.0)
        assert observe(0.0)["history_cursor"] == 0


@pytest.mark.usefixtures("require_engine")
def test_vector_delta_matches_full_observation_after_real_action_and_wait():
    with InProcessEngine("black_mage") as engine, engine.create_backend(max_history=None) as backend:
        assert backend.submit_action(0.0, "fire_iii", actual_cast_seconds=0.0).accepted
        first = backend.observe_vector_delta_at(0.1, after_sequence=0)
        assert first.context["history_cursor"] == 1
        backend.record_policy_action(0.1, "ogcd_wait")
        full = backend.observe_at(0.1, format="vector")
        for cursor in (0, 1, 2):
            delta = backend.observe_vector_delta_at(0.1, after_sequence=cursor)
            assert (delta.timestamp, delta.format, delta.next_scheduled_event_time) == (
                full.timestamp, full.format, full.next_scheduled_event_time,
            )
            history = full.context["state_history_context"]
            assert delta.context == {
                **full.context,
                "history_start": cursor,
                "skill_history_context": full.context["skill_history_context"][cursor:],
                "state_history_context": {
                    **history,
                    "tokens": history["tokens"][cursor:],
                    "execution_metrics": history["execution_metrics"][cursor:],
                },
            }
        with pytest.raises(RuntimeError, match="history cursor"):
            backend.observe_vector_delta_at(1.0, after_sequence=3)
        backend.init(max_history=1)
        with pytest.raises(RuntimeError, match="full history retention"):
            backend.observe_vector_delta_at(0.0, after_sequence=0)


@pytest.mark.usefixtures("require_engine")
@pytest.mark.parametrize("job,actions", [
    ("black_mage", ("fire_iii", "blizzard_iii")),
    ("machinist", ("heated_split_shot", "heated_slug_shot")),
])
def test_packet_matches_public_replay_and_decodes_after_engine_close(job, actions):
    requests = [{"timestamp": timestamp, "skill_key": action, "actual_cast_seconds": 0.0}
                for timestamp, action in zip((0.0, 3.0), actions, strict=True)]
    facts = [{"timestamp": 1.0, "event_kind": "player_death"},
             {"timestamp": 2.0, "event_kind": "player_revived", "mp": 3000}]
    with InProcessEngine(job) as engine, engine.create_backend(max_history=None, actual_base_gcd=2.46) as backend:
        expected = backend_module.replay_policy_sequence(backend, requests, facts)
        backend.init(actual_base_gcd=2.46, initial_timestamp=0.0)
        packet = backend.replay_policy_sequence_packet(json.dumps(requests), json.dumps(facts))
    assert type(packet) is bytes
    gc.collect()
    decoded = pickle.loads(packet)
    assert decoded == expected
    decoded.clear()
    assert pickle.loads(packet) == expected


@pytest.mark.usefixtures("require_engine")
@pytest.mark.parametrize("format", ["seconds", "gcd", "vector"])
def test_observations_are_independent_after_caller_mutation_and_reset(format):
    from copy import deepcopy

    with InProcessEngine("black_mage") as engine, engine.create_backend(max_history=2) as backend:
        assert backend.submit_action(0, "blizzard_iii").accepted
        backend.advance_to(4)
        with pytest.raises(RuntimeError, match="action window"):
            backend.record_policy_action(4, "ogcd_wait")
        first = backend.observe_at(4, format=format).context
        expected = deepcopy(first)
        if format == "vector":
            first["state_history_context"]["tokens"][0]["player_state"][0] = 123456
            first["skill_history_context"][0]["skill_key"] = "caller_mutation"
        else:
            first.clear()
        assert backend.observe_at(4, format=format).context == expected
        backend.init(initial_timestamp=0)
        fresh = backend.observe_at(0, format="vector").context
        assert fresh["skill_history_context"] == []


@pytest.mark.parametrize("job,action", [("black_mage", "blizzard_iii"), ("machinist", "heated_split_shot")])
def test_sixteen_python_threads_share_one_engine_without_context_leaks(job, action, require_engine):
    def replay(backend, index):
        contexts = []
        for step in range(5):
            timestamp = index * 100 + step * 6.0
            backend.apply_external_events([{
                "timestamp": timestamp, "event_kind": "target_count_changed", "target_count": 1 + index % 3,
            }])
            assert backend.submit_action(timestamp, action, actual_cast_seconds=0.0).accepted
            backend.advance_to(timestamp + 0.6)
            backend.record_policy_action(timestamp + 0.6, "ogcd_wait")
            context = backend.observe_at(timestamp + 4, format="vector")
            assert isinstance(context.context, dict)
            assert len(context.context["skill_history_context"]) <= 4
            contexts.append(context)
        return contexts

    expected = []
    for index in range(16):
        with InProcessEngine(job) as engine, engine.create_backend(max_history=4, actual_base_gcd=2.0 + index * 0.03, initial_timestamp=index * 100) as backend:
            expected.append(replay(backend, index))

    barrier = Barrier(16)
    with InProcessEngine(job, capacity=16) as engine:
        queues = [engine.create_backend(max_history=4, actual_base_gcd=2.0 + index * 0.03,
                                        initial_timestamp=index * 100) for index in range(16)]
        assert engine.active_count == 16
        assert len({queue.queue_id for queue in queues}) == 16

        def run(index):
            with queues[index] as backend:
                barrier.wait(timeout=20)
                return replay(backend, index)

        with ThreadPoolExecutor(max_workers=16) as workers:
            actual = list(workers.map(run, range(16)))
        assert actual == expected
        assert engine.active_count == 0


def test_capacity_reset_close_and_failed_creation_are_isolated(require_engine):
    with InProcessEngine("black_mage", capacity=2) as engine:
        first = engine.create_backend(max_history=4)
        second = engine.create_backend(max_history=None)
        old_id = first.queue_id
        with pytest.raises(RuntimeError, match="capacity reached"):
            engine.create_backend(max_history=4)
        assert engine.active_count == 2
        assert first.submit_action(0, "fire_iii", actual_cast_seconds=0.0).accepted
        first.record_policy_action(0, "ogcd_wait")
        with pytest.raises(RuntimeError):
            first.init(actual_base_gcd=float("nan"))
        assert first.statistics()["policy_history_count"] == 1
        assert first.init(actual_base_gcd=2.1, initial_timestamp=100, fight_remaining=80) == 100
        assert first.queue_id == old_id
        assert first.statistics()["policy_history_count"] == 0
        assert first.statistics()["action_history_count"] == 0
        assert second.statistics()["timestamp"] == 0
        first.close()
        first.close()
        with pytest.raises(OverflowError):
            engine.create_backend(max_history=-1)
        assert engine.active_count == 1
        with engine.create_backend(max_history=4) as replacement:
            assert replacement.queue_id != old_id
            with pytest.raises(RuntimeError, match="closed"):
                first.advance_to(100)
            assert replacement.advance_to(0).timestamp == 0
        assert second.submit_action(0, "blizzard_iii").accepted
    with pytest.raises(RuntimeError, match="closed"):
        second.advance_to(4)
    second.close()


def test_six_conversion_workers_share_engine_and_preserve_full_history(require_engine):
    payload = {
        "fight_id": "shared_conversion", "job_tag": "black_mage", "duration": 30.0,
        "gcd_time": 2.46,
        "scene_context": build_test_scene_context(targetable_tokens=[
            targetable_window_token(0, 30, targetable=True, segment_kind="combat"),
        ]),
        "actions": [
            {"time_offset": time, "request_time_offset": time, "time_gap": 6.0,
             "action_key": key, "fight_remaining": 30.0 - time, "anchor": "combat"}
            for time, key in [(0.0, "fire_iii"), (6.0, "high_thunder"),
                              (12.0, "blizzard_iii"), (18.0, "fire_iii")]
        ],
    }
    with InProcessEngine("black_mage") as engine, engine.create_backend(actual_base_gcd=2.46, max_history=None) as backend:
        expected = build_training_samples(backend, payload)

    barrier = Barrier(6)
    with InProcessEngine("black_mage", capacity=6) as engine:
        def convert(_):
            with engine.create_backend(max_history=None, actual_base_gcd=2.46) as backend:
                barrier.wait(timeout=20)
                result = build_training_samples(backend, payload)
                assert result["resolved_sequence"] == expected["resolved_sequence"]
                return result

        with ThreadPoolExecutor(max_workers=6) as workers:
            results = list(workers.map(convert, range(6)))
        assert all(result == expected for result in results)
        assert engine.active_count == 0


@pytest.mark.parametrize("capacity", [0, -1, 101, 1.5, True, False])
def test_invalid_capacity_is_rejected_before_loading_runtime(capacity, monkeypatch):
    monkeypatch.setattr(
        backend_module, "_load_native_module",
        lambda: pytest.fail("非法队列容量必须在加载原生扩展前拒绝"),
    )
    with pytest.raises(ValueError, match="capacity"):
        InProcessEngine("black_mage", capacity=capacity)


@pytest.mark.parametrize("old_contract", [True, False], ids=["reject_v18", "accept_current"])
def test_loader_checks_native_contract_before_creating_engine(old_contract, monkeypatch):
    """通过真实加载入口校验版本门禁，不依赖本机已有旧扩展。"""
    expected_version = SIDECAR_CONTRACT_VERSION
    assert expected_version > 18
    native = ModuleType("fight_engine_native")
    native.CONTRACT_VERSION = 18 if old_contract else expected_version
    monkeypatch.setitem(sys.modules, "fight_engine_native", native)
    monkeypatch.setattr(backend_module, "_NATIVE_MODULE", None)

    if old_contract:
        with pytest.raises(RuntimeError, match=rf"expected={expected_version}, native=18"):
            InProcessEngine("black_mage", capacity=1)
        assert backend_module._NATIVE_MODULE is None
    else:
        loaded = backend_module._load_native_module()
        assert loaded is native
        assert backend_module._load_native_module() is loaded


def test_python_queue_capacity_matches_native_limit(require_engine):
    native = backend_module._load_native_module()
    assert MAX_QUEUE_CAPACITY == native.MAX_QUEUE_CAPACITY == 100


def test_default_engine_holds_one_hundred_independent_queues_and_reuses_capacity(require_engine):
    """默认容量不预建队列；满载后的拒绝和回收不影响其他队列的状态。"""
    with InProcessEngine("black_mage") as engine:
        assert engine.capacity == 100
        assert engine.active_count == 0
        queues = [
            engine.create_backend(
                max_history=None, actual_base_gcd=2.0 + index * 0.005,
                initial_timestamp=index * 100.0,
            )
            for index in range(100)
        ]
        assert engine.active_count == 100
        assert len({queue.queue_id for queue in queues}) == 100
        with pytest.raises(RuntimeError, match="capacity reached"):
            engine.create_backend(max_history=None)
        assert engine.active_count == 100

        # 先分别提交不同时间和动作，再回读所有队列，捕获后续操作造成的串状态。
        actions = ["fire_iii" if index % 2 == 0 else "blizzard_iii" for index in range(100)]
        for index, (backend, action) in enumerate(zip(queues, actions, strict=True)):
            assert backend.statistics()["timestamp"] == index * 100.0
            assert backend.statistics()["action_history_count"] == 0
            assert backend.submit_action(index * 100.0, action, actual_cast_seconds=0.0).accepted
        for index, (backend, action) in enumerate(zip(queues, actions, strict=True)):
            timestamp = index * 100.0
            scalar = backend.observe_at(timestamp, format="seconds").context
            assert scalar["time_seconds"] == timestamp
            assert scalar["gcd_remaining_seconds"] == pytest.approx(2.0 + index * 0.005)
            canonical = backend.observe_at(
                timestamp, format="vector",
            ).context
            assert [row["skill_key"] for row in canonical["skill_history_context"]] == [action]

        released = queues[37]
        released_id = released.queue_id
        released.close()
        assert engine.active_count == 99
        with engine.create_backend(
            max_history=None, actual_base_gcd=2.37, initial_timestamp=12345.0,
        ) as replacement:
            assert engine.active_count == 100
            assert replacement.queue_id not in {queue.queue_id for queue in queues if queue is not released}
            assert replacement.queue_id != released_id
            assert replacement.statistics()["timestamp"] == 12345.0
            assert replacement.statistics()["action_history_count"] == 0
            assert replacement.submit_action(12345.0, "blizzard_iii", actual_cast_seconds=0.0).accepted
            assert queues[38].statistics()["timestamp"] == 3800.0
            assert queues[38].statistics()["action_history_count"] == 1
            with pytest.raises(RuntimeError, match="closed"):
                released.advance_to(3700.0)
        assert engine.active_count == 99


def test_external_fact_batch_is_atomic_and_accepts_single_element(require_engine):
    with InProcessEngine("black_mage", capacity=1) as engine, engine.create_backend(max_history=None) as backend:
        before = backend.statistics()
        with pytest.raises(RuntimeError):
            backend.apply_external_events([
                {"timestamp": 1.0, "event_kind": "movement_changed", "value": True},
                {"timestamp": 1.0, "event_kind": "target_count_changed", "target_count": -1},
            ])
        assert backend.statistics() == before
        applied = backend.apply_external_events([
            {"timestamp": 1.0, "event_kind": "movement_changed", "value": True},
            {"timestamp": 1.0, "event_kind": "target_count_changed", "target_count": 2},
        ])
        assert applied.accepted
        assert applied.timestamp == 1.0
        canonical = backend.observe_at(1.0, format="vector").context
        current = canonical["current_state_context"]
        index = current["player_state_feature_keys"].index("request_state.is_moving")
        assert current["tokens"][0]["player_state"][index] == 1.0
        assert backend.apply_external_events([
            {"timestamp": 1.0, "event_kind": "movement_changed", "value": False},
        ]).accepted
        assert backend.validate_at(1.0, "fire_iii").legal


def test_death_returns_special_token_without_changing_model_inputs(require_engine):
    with InProcessEngine("black_mage", capacity=1) as engine, engine.create_backend(max_history=None) as backend:
        ordinary = backend.apply_external_events([
            {"timestamp": 0.0, "event_kind": "target_count_changed", "target_count": 1},
        ])
        assert ordinary.token is None
        assert ordinary.history_cursor is None
        assert "history_markers" not in backend.observe_at(0.0, format="vector").context
        assert backend.submit_action(0.0, "fire_iii").accepted
        assert backend.submit_action(4.0, "high_thunder").accepted

        death = backend.apply_external_events([
            {"timestamp": 6.0, "event_kind": "player_death"},
        ])

        assert death.accepted
        assert death.token == "<dead/>"
        assert death.history_cursor == 2
        context = backend.observe_at(6.0, format="vector").context
        frozen_markers = context["history_markers"]
        expected = [{"token": "<dead/>", "timestamp": 6.0, "after_history_length": 2}]
        assert frozen_markers == expected
        assert not any(context["action_legal_mask"])
        delta = backend.observe_vector_delta_at(6.0, after_sequence=2).context
        assert delta["history_markers"] == expected
        delta["history_markers"][0]["after_history_length"] = -1
        assert backend.observe_at(6.0, format="vector").context == context
        current = context["current_state_context"]
        token = current["tokens"][0]
        assert sum(len(values) for values in token.values()) == 230
        assert len(context["action_keys"]) == 25
        assert [row["skill_key"] for row in context["skill_history_context"]] == ["fire_iii", "high_thunder"]
        fields = {
            group: dict(zip(current[f"{group}_feature_keys"], values, strict=True))
            for group, values in token.items()
        }
        assert fields["player_state"]["request_state.mp"] == 0
        for group in ("buff_state", "resource_state"):
            assert all(value == 0 for key, value in fields[group].items() if key.startswith("request_state."))
        assert fields["target_buff_state"]["request_state.target.high_thunder.active"] == 1
        backend.init()
        assert "history_markers" not in backend.observe_at(0.0, format="vector").context
        assert frozen_markers == expected
