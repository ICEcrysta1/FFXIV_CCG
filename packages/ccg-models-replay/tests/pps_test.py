"""自回归 PPS 指标测试。"""

from __future__ import annotations

from types import SimpleNamespace

import ccg_models_replay.pps as pps_module
import pytest
from ccg_contracts.data_spec import DataSpec
from ccg_contracts.policy import ModelConfig
from ccg_contracts.schema import (
    SceneWindowSchema,
    StateFeatureGroup,
    StateFeatureLayout,
    TrainingSchema,
)
from ccg_contracts.skill_vocab import SkillVocab
from ccg_data.encoding.normalizer import Normalizer
from ccg_fixtures.scene import (
    build_test_scene_context,
    forced_movement_window_token,
    targetable_window_token,
)
from ccg_kernels.pytorch.backend import torch
from ccg_models_replay.context import LiveBatchBuilder, SceneTemplateProvider
from ccg_models_replay.parallel import ParallelRollouts, TrainingPolicyBackend
from ccg_models_replay.pps import (
    PpsResult,
    _infer_initial_base_gcd,
    _run_rollout,
    _select_legal_action,
    evaluate_validation_pps,
)
from ccg_models_replay.replay import (
    read_replay_cumulative_potency,
    replay_potency_per_second,
)
from ccg_runtime.scene.state import SceneFactScheduler


class _FakeState:
    def __init__(self):
        self.cumulative_potency = 0.0
        self.cumulative_dot_potency = 0.0
        self.action_index = 0
        self.gcd_index = 0
        self.time = 0.0
        self.gcd_remaining = 0.0
        self.cast_remaining = 0.0
        self.fight_remaining = 600.0


class _FakeBackend:
    """最小绝对时间后端桩：驱动 PPS 的 observe/submit/advance 接口。"""

    def __init__(self, *, initial_time=0.0):
        self.state = _FakeState()
        self.state.time = initial_time

    def observe_at(self, timestamp):
        assert timestamp >= self.state.time
        self.state.gcd_remaining = max(0.0, self.state.gcd_remaining - (timestamp - self.state.time))
        self.state.time = timestamp
        return SimpleNamespace(
            timestamp=timestamp,
            next_scheduled_event_time=None,
            context={
                "gcd_index": self.state.gcd_index,
                "gcd_remaining_seconds": self.state.gcd_remaining,
                "cast_remaining_seconds": self.state.cast_remaining,
                "execution_metrics": {
                    "cumulative_potency": self.state.cumulative_potency,
                    "cumulative_dot_potency": self.state.cumulative_dot_potency,
                },
            },
        )

    def submit_action(self, _timestamp, _action_key, **kwargs):
        del kwargs
        state = self.state
        state.action_index += 1
        is_gcd = state.action_index in {2, 3, 5}
        if is_gcd:
            state.gcd_index += 1
            state.cumulative_potency += 100.0
            state.cumulative_dot_potency += 20.0
        state.gcd_remaining = 1.0 if is_gcd else 0.0
        return SimpleNamespace(
            accepted=True,
            queued=False,
            reason="",
            accepted_timestamp=state.time,
            effect_timestamp=state.time,
        )

class _FakeBatcher:
    @staticmethod
    def build_raw(_state):
        return (
            {"action_legal_mask": torch.tensor([[True, False]])},
            ["gcd", "illegal"],
        )


def test_cumulative_pps_reads_independent_execution_metadata_without_model_state():
    """PPS 不依赖模型特征或历史保留长度，读取最终真实统计。"""
    state = SimpleNamespace(context={
        "execution_metrics": {"cumulative_potency": 300.0, "cumulative_dot_potency": 60.0},
    })
    assert read_replay_cumulative_potency(state) == (300.0, 60.0)
    state.timestamp = 0.0
    assert replay_potency_per_second(state, 0.0) == (300.0, 60.0, 0.0, None)


@pytest.mark.parametrize("metrics", [None, {}, {"cumulative_potency": 1.0}])
def test_cumulative_pps_requires_independent_execution_metadata(metrics):
    with pytest.raises(RuntimeError, match="cumulative potency execution metrics"):
        read_replay_cumulative_potency(SimpleNamespace(context={"execution_metrics": metrics}))


def test_real_cumulative_pps_tracks_dot_ticks_without_cumulative_model_fields(cs_backend):
    """Rust 真实观测能取得最后一次请求之后的 DoT 结算。"""
    assert cs_backend.submit_action(0.0, "fire_iii").accepted
    cs_backend.advance_to(4.0)
    assert cs_backend.submit_action(4.0, "high_thunder").accepted
    before = read_replay_cumulative_potency(cs_backend.observe_at(4.25))
    after = read_replay_cumulative_potency(cs_backend.observe_at(8.0))
    assert after[0] > 0.0
    assert after[1] > before[1]
    canonical = cs_backend.observe_at(8.0, format="vector", next_observation_timestamp=8.0).context
    for key in ("current_state_context", "state_history_context"):
        fields = canonical[key]["target_buff_state_feature_keys"]
        assert not any("cumulative" in field for field in fields)
    metrics = canonical["state_history_context"]["execution_metrics"]
    assert all("cumulative_potency" in metric and "cumulative_dot_potency" in metric for metric in metrics)


class _FakePolicy:
    @staticmethod
    def raw_logits(_batch, _action_keys):
        return torch.tensor([[2.0, 100.0]])


def test_real_pps_counts_queued_gcds_and_masks_policy_wait(cs_backend, monkeypatch):
    # 连续瞬发制造完整插入窗口，真实 Sidecar 负责排队与瞬发资源消耗。
    cs_backend.submit_action(0.0, "swiftcast")
    cs_backend.submit_action(0.0, "triplecast")
    canonical = cs_backend.observe_at(0.0, format="vector", next_observation_timestamp=0.0).context
    state_context = canonical["current_state_context"]
    groups = {group: state_context[f"{group}_feature_keys"]
              for group in ("player_state", "buff_state", "target_buff_state", "resource_state")}
    keys = tuple(canonical["action_keys"])
    from ccg_contracts.action_space import ActionSpace
    action_space = ActionSpace.from_job_tag("black_mage")
    schema = TrainingSchema(
        scene_context_mode="absolute",
        state_groups=tuple(StateFeatureGroup(group, f"{group}_feature_keys", tuple(fields), "anchored_delta")
                           for group, fields in groups.items()) + (
            StateFeatureGroup("skill_state", "skill_state_feature_keys",
                              tuple(state_context["skill_state_feature_keys"]), "absolute_numeric"),
        ),
        state_snapshots=("previous_action_after", "request_state"), skill_history_fields=("kind",),
        scene_windows=(SceneWindowSchema.from_feature_keys(
            context_key="targetable_window_context", scene_type_id=0,
            feature_keys=("start_offset_seconds", "end_offset_seconds", "duration_seconds"),
        ),),
    )
    normalizer = Normalizer()
    normalizer.ensure_job_resources("black_mage")
    builder = LiveBatchBuilder(
        backend=cs_backend,
        vocab=SimpleNamespace(require_lookup=lambda value, **kwargs: value),
        normalizer=normalizer, schema=schema,
        skill_feature_names=("kind",),
        scene_provider=SceneTemplateProvider.empty(3),
        device=torch.device("cpu"), max_history=20,
        model_config=ModelConfig(context_capacity=42),
        action_keys=keys, action_is_gcd=action_space.action_is_gcd,
    )

    class Policy:
        @staticmethod
        def raw_logits(_batch, keys):
            return torch.tensor([[100.0 if key == "blizzard_iii" else
                                  90.0 if key == "ogcd_wait" else -1000.0 for key in keys]])

    submissions = []
    submit = cs_backend.submit_action

    def tracked_submit(timestamp, key):
        result = submit(timestamp, key)
        submissions.append(result)
        return result

    monkeypatch.setattr(cs_backend, "submit_action", tracked_submit)
    result = _run_rollout(Policy(), cs_backend, builder, end_time=5.1, normalization=1000.0,
                          expected_action_keys=keys)
    assert result.output_gcds == 3
    assert result.cumulative_potency > 0
    assert len(submissions) == 3
    assert [item.request_timestamp for item in submissions] == pytest.approx([0.0, 2.45, 4.9])
    assert [item.queued for item in submissions] == [False, True, True]


@pytest.mark.parametrize(
    ("logits", "legal", "expected_index", "expected_has_legal"),
    (
        ([1.0, 10.0, 2.0], [True, False, True], 2, True),
        ([1.0, 10.0], [False, False], 0, False),
    ),
)
def test_select_legal_action_returns_index_and_legality(
    logits,
    legal,
    expected_index,
    expected_has_legal,
):
    selected_index, has_legal = _select_legal_action(
        torch.tensor(logits),
        torch.tensor(legal),
    )

    assert selected_index == expected_index
    assert has_legal is expected_has_legal


def test_pps_rollout_counts_output_gcds_and_includes_dot_potency():
    result = _run_rollout(
        _FakePolicy(),
        _FakeBackend(),
        _FakeBatcher(),
        end_time=4.0,
        normalization=1000.0,
        expected_action_keys=("gcd", "illegal"),
    )

    assert result.output_gcds == 3
    assert result.cumulative_potency == pytest.approx(300.0)
    assert result.cumulative_dot_potency == pytest.approx(60.0)
    assert result.duration_seconds == pytest.approx(4.0)
    assert result.pps == pytest.approx(90.0)
    assert result.normalized_pps == pytest.approx(0.09)


def test_pps_rollout_rejects_action_order_mismatch():
    with pytest.raises(ValueError, match="action order mismatch"):
        _run_rollout(
            _FakePolicy(),
            _FakeBackend(),
            _FakeBatcher(),
            end_time=1.0,
            normalization=1000.0,
            expected_action_keys=("illegal", "gcd"),
        )


def test_pps_rejects_empty_time_window():
    with pytest.raises(ValueError, match="positive replay window"):
        _run_rollout(
            _FakePolicy(), _FakeBackend(), _FakeBatcher(), initial_time=2.0, end_time=2.0,
            normalization=400.0, expected_action_keys=("gcd", "illegal"),
        )


def test_validation_rollout_stops_at_fight_end_and_uses_executed_history():
    class FakeBackend(_FakeBackend):
        def submit_action(self, timestamp, _action_key, **kwargs):
            del kwargs
            self.state.time = float(timestamp)
            self.state.cast_remaining = 1.0
            self.state.action_index += 1
            self.state.gcd_index += 1
            self.state.cumulative_potency += 100.0
            self.state.cumulative_dot_potency += 20.0
            return SimpleNamespace(
                accepted=True,
                queued=False,
                reason="",
                accepted_timestamp=self.state.time,
                effect_timestamp=self.state.time + 0.5,
            )

    result = _run_rollout(
        _FakePolicy(),
        FakeBackend(initial_time=-1.0),
        _FakeBatcher(),
        initial_time=-1.0,
        end_time=2.5,
        normalization=1000.0,
        expected_action_keys=("gcd", "illegal"),
        source_label="test-fight",
    )

    # 每次动作占用 1 秒，最后一次只推进到副本结束；所有伤害都来自已执行历史。
    assert result.output_gcds == 4
    assert result.cumulative_potency == pytest.approx(400.0)
    assert result.cumulative_dot_potency == pytest.approx(80.0)
    assert result.duration_seconds == pytest.approx(3.5)
    assert result.pps == pytest.approx(480.0 / 3.5)
    assert result.normalized_pps == pytest.approx(0.48 / 3.5)


def test_empty_rollout_rejects_no_legal_action_without_future_events():
    class NoLegalBatcher:
        @staticmethod
        def build_raw(_state):
            return (
                {"action_legal_mask": torch.tensor([[False, False]])},
                ["gcd", "illegal"],
            )

    with pytest.raises(RuntimeError, match="no legal action"):
        _run_rollout(
            _FakePolicy(),
            _FakeBackend(),
            NoLegalBatcher(),
            end_time=3.5,
            normalization=1000.0,
            expected_action_keys=("gcd", "illegal"),
        )


def test_validation_resumes_after_downtime_and_movement_and_settles_last_dot():
    scene = SceneFactScheduler(build_test_scene_context(
        targetable_tokens=[targetable_window_token(0.0, 2.0, targetable=False, segment_kind="downtime")],
        forced_movement_tokens=[forced_movement_window_token(1.0, 4.0)],
    ))
    submitted = []

    class Backend(_FakeBackend):
        def apply_external_events(self, events):
            return SimpleNamespace(accepted=True)

        def submit_action(self, timestamp, action):
            submitted.append(timestamp)
            self.state.cumulative_potency = 150.0
            return super().submit_action(timestamp, action)

        def observe_at(self, timestamp):
            if timestamp >= 5.0:
                self.state.cumulative_dot_potency = 30.0
            return super().observe_at(timestamp)

    class Batcher:
        @staticmethod
        def build_raw(state):
            status = scene.state_at(state.timestamp)
            legal = status.boss_targetable and not status.is_moving and not submitted
            return {"action_legal_mask": torch.tensor([[legal, False]])}, ["first", "illegal"]

    result = _run_rollout(
        _FakePolicy(), Backend(), Batcher(), scene=scene, end_time=6.0,
        normalization=400.0, expected_action_keys=("first", "illegal"),
    )
    assert submitted == pytest.approx([3.5])
    assert result.output_gcds == 0
    assert result.duration_seconds == 6.0
    assert result.pps == pytest.approx(30.0)


@pytest.mark.parametrize("base_gcd,haste", ((2.4, False), (2.07, True)))
def test_validation_pps_recovers_initial_base_gcd_from_saved_current_state(base_gcd, haste):
    schema = TrainingSchema(
        scene_context_mode="absolute_from_fight_scene_context", scene_windows=(),
        state_groups=(
            StateFeatureGroup("player_state", "player_state_feature_keys",
                ("previous_action_after.current_gcd_seconds", "request_state.current_gcd_seconds", "request_state.time_seconds"), "anchored_delta"),
            StateFeatureGroup("buff_state", "buff_state_feature_keys",
                ("previous_action_after.job.ley_lines.active", "request_state.job.ley_lines.active"), "anchored_delta"),
            StateFeatureGroup("skill_state", "skill_state_feature_keys",
                tuple(f"{snapshot}.test.{field}" for snapshot in ("previous_action_after", "request_state")
                      for field in ("available", "current_charges", "next_cooldown_seconds")), "absolute_numeric"),
        ), state_snapshots=("previous_action_after", "request_state"), skill_history_fields=(),
    )
    actual_gcd = base_gcd * (0.85 if haste else 1.0)
    previous_gcd = 2.9
    request_gcd = actual_gcd

    class Reader:
        @staticmethod
        def sample(_index):
            return {
                "current_state_abs_values": torch.tensor([previous_gcd, request_gcd, 0.0, float(not haste), float(haste)]),
                "current_state_null_mask": torch.zeros(5, dtype=torch.bool),
            }
    Reader.schema = schema
    Reader.action_keys = ("test",)

    assert _infer_initial_base_gcd(
        Reader(),
        job_tag="black_mage",
    ) == pytest.approx(base_gcd)


@pytest.mark.parametrize("missing_state,null_gcd,gcd", ((True, False, 2.5), (False, True, 2.5), (False, False, 0.0)))
def test_initial_pps_state_cannot_silently_fall_back_to_local_gcd(missing_state, null_gcd, gcd):
    keys = ("previous_action_after.current_gcd_seconds", "request_state.current_gcd_seconds", "request_state.time_seconds")
    groups = (
        StateFeatureGroup("player_state", "player_state_feature_keys", keys, "anchored_delta"),
        StateFeatureGroup("skill_state", "skill_state_feature_keys",
                          tuple(f"{snapshot}.test.{field}" for snapshot in ("previous_action_after", "request_state")
                                for field in ("available", "current_charges", "next_cooldown_seconds")), "absolute_numeric"),
    )
    schema = SimpleNamespace(state_layout=lambda actions: StateFeatureLayout(
        groups, ("previous_action_after", "request_state"), actions))
    values = {} if missing_state else {
        "current_state_abs_values": torch.tensor([gcd, gcd, 0.0]),
        "current_state_null_mask": torch.tensor([False, null_gcd, False]),
    }
    reader = SimpleNamespace(schema=schema, action_keys=("test",), sample=lambda _index: values)
    with pytest.raises(ValueError, match="missing initial current state|has null|invalid initial base GCD"):
        _infer_initial_base_gcd(reader, job_tag="machinist")


def test_real_validation_runs_to_end_with_a_small_history_window():
    """真实队列保留四条记录也必须跑完整场，最终 PPS 与完整记录相同。"""
    from ccg_fixtures.scene import require_inprocess_backend
    from ccg_models_replay.scheduler import gcd_request_delay
    from ccg_runtime.engine.backend import InProcessEngine

    require_inprocess_backend()
    results = []
    with InProcessEngine("machinist", capacity=2) as engine:
        for history_limit in (None, 4):
            with engine.create_backend(max_history=history_limit, fight_remaining=180) as backend:
                class Batcher:
                    def build_raw(self, state):
                        legal = backend.validate_at(state.timestamp, "heated_split_shot").legal
                        wait = gcd_request_delay(state) > 1e-6
                        return ({"action_legal_mask": torch.tensor([[legal, wait]])},
                                ("heated_split_shot", "ogcd_wait"))

                result = _run_rollout(
                    _FakePolicy(), backend, Batcher(),
                    end_time=180, normalization=1000,
                    expected_action_keys=("heated_split_shot", "ogcd_wait"),
                    source_label="full-duration-regression",
                )
                assert backend.statistics()["timestamp"] == pytest.approx(180)
                assert result.output_gcds > 40
                if history_limit is not None:
                    assert backend.statistics()["action_history_count"] <= history_limit
                    assert backend.statistics()["policy_history_count"] <= history_limit
                results.append(result)
    assert results[0] == results[1]


@pytest.mark.parametrize("cache_was_enabled", [False, True])
@pytest.mark.parametrize("use_kv_cache", [False, True])
def test_validation_pps_uses_context_budget_and_retains_complete_raw_history(
    monkeypatch, dataset, cache_was_enabled, use_kv_cache
):
    spec = DataSpec.from_dataset(dataset)
    cache_events = []

    class FakeModel(torch.nn.Module):
        _kv_cache_enabled = cache_was_enabled

        def enable_kv_cache(self, enabled):
            self._kv_cache_enabled = enabled
            cache_events.append(enabled)

        def forward(self, batch):
            assert self._kv_cache_enabled is use_kv_cache
            return {"logits": torch.ones_like(batch["action_legal_mask"], dtype=torch.float32)}

    durations = iter((1.0, 2.0, 3.0))

    def fake_rollout(policy, backend, batcher, *, initial_time, expected_action_keys, **kwargs):
        assert backend.statistics()["timestamp"] == pytest.approx(initial_time)
        assert backend._max_history is None
        assert batcher._max_history is None
        batch, keys = batcher.build_raw(backend.observe_at(initial_time))
        policy.raw_logits(batch, keys)
        duration = next(durations)
        return PpsResult(1, 120.0, 0.0, duration, 120.0 / duration, 0.12 / duration)

    monkeypatch.setattr(pps_module, "_run_rollout", fake_rollout)
    config = SimpleNamespace(
        model=ModelConfig(context_capacity=75),
        pps=SimpleNamespace(enabled=True, normalization=1000.0, use_kv_cache=use_kv_cache),
        precision="float32",
    )
    model = FakeModel()
    result = evaluate_validation_pps(
        model=model,
        dataset=dataset,
        data_spec=spec,
        vocab=SkillVocab.build_from_job_tag(spec.job_tag),
        config=config,
        device=torch.device("cpu"),
    )
    assert result["val_pps"] == pytest.approx((120 + 60 + 40) / 3)
    assert result["val_pps_normalized"] == pytest.approx(result["val_pps"] / 1000)
    assert result["val_pps_duration_seconds"] == 6.0
    assert model._kv_cache_enabled is cache_was_enabled
    assert cache_events == [use_kv_cache] * int(result["val_pps_fights"]) + [cache_was_enabled]


@pytest.mark.parametrize("workers", [1, 3, 16])
def test_validation_real_queues_match_serial_and_release(dataset, monkeypatch, workers):
    spec = DataSpec.from_dataset(dataset)
    vocab = SkillVocab.build_from_job_tag(spec.job_tag)

    class FixedPolicy(torch.nn.Module):
        _kv_cache_enabled = False

        def enable_kv_cache(self, enabled):
            self._kv_cache_enabled = enabled

        def __init__(self):
            super().__init__()
            self.batch_sizes = []
            self.config = ModelConfig(context_capacity=12, history_reset_keep=4)

        def forward(self, batch):
            self.batch_sizes.append(batch["action_legal_mask"].shape[0])
            values = torch.full_like(batch["action_legal_mask"], -10, dtype=torch.float32)
            for key, score in (("fire_iii", 4), ("blizzard_iii", 3), ("ogcd_wait", 2)):
                values[:, spec.action_keys.index(key)] = score
            return {"logits": values}

    config = SimpleNamespace(
        model=ModelConfig(context_capacity=12, history_reset_keep=4),
        pps=SimpleNamespace(enabled=True, normalization=1000, use_kv_cache=False),
        precision="float32",
    )
    model = FixedPolicy()
    monkeypatch.setenv("AUTOREGRESSIVE_REPLAY_WORKERS", "1")
    kwargs = {
        "model": model, "dataset": dataset, "data_spec": spec,
        "vocab": vocab, "config": config, "device": torch.device("cpu"),
    }
    expected = evaluate_validation_pps(**kwargs)
    model.batch_sizes.clear()
    monkeypatch.setenv("AUTOREGRESSIVE_REPLAY_WORKERS", str(workers))
    actual = evaluate_validation_pps(**kwargs)
    assert actual == expected
    assert actual["val_pps_output_gcds"] > 0
    assert max(model.batch_sizes) == min(workers, 3)


def test_sixteen_real_queues_keep_bounded_history_for_180_seconds():
    from ccg_models_replay.scheduler import gcd_request_delay

    keys = ("heated_split_shot", "ogcd_wait")
    batch_sizes = []
    class FixedPolicy(torch.nn.Module):
        _kv_cache_enabled = False

        def enable_kv_cache(self, enabled):
            self._kv_cache_enabled = enabled

        config = ModelConfig(context_capacity=12, history_reset_keep=4)
        def forward(self, batch):
            size = batch["action_legal_mask"].shape[0]
            batch_sizes.append(size)
            return {"logits": torch.tensor([[2.0, 1.0]]).expand(size, -1)}
    policy = TrainingPolicyBackend(
        FixedPolicy(), device=torch.device("cpu"), precision="float32",
    )

    def worker(index, client, engine):
        with engine.create_backend(max_history=4, fight_remaining=180) as backend:
            class Batcher:
                def build_raw(self, state):
                    legal = backend.validate_at(state.timestamp, keys[0]).legal
                    wait = gcd_request_delay(state) > 1e-6
                    return {"action_legal_mask": torch.tensor([[legal, wait]])}, keys
            result = _run_rollout(
                client, backend, Batcher(), end_time=180,
                normalization=1000,
                expected_action_keys=keys, source_label=str(index),
            )
            stats = backend.statistics()
            assert stats["timestamp"] == pytest.approx(180)
            assert stats["action_history_count"] <= 4
            assert stats["policy_history_count"] <= 4
            assert stats["pending_event_count"] <= 8
            return result

    with ParallelRollouts(policy, job_tag="machinist", workers=16) as pool:
        results = list(pool.map(worker, range(17)))
        assert pool.engine.active_count == 0
    assert max(batch_sizes) == 16
    assert all(result == results[0] for result in results)
    assert results[0].output_gcds > 40
