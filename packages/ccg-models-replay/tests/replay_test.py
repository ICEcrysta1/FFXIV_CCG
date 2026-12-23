"""自回归回放与会话生命周期测试。"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from ccg_models_replay import replay as replay_module
from ccg_models_replay.replay import (
    AutoregressiveReplay,
    AutoregressiveReplaySession,
    NoLegalActionError,
    ReplayCacheStore,
    ReplayResult,
    ReplayRow,
    ReplaySnapshot,
    _resolve_device,
)
from ccg_runtime.inprocess_backend import InProcessEngine

from common.policy.data import SkillVocab
from common.policy.model import RepetitionConfig
from common.policy.replay import AutoregressiveReplayConfig

_FAKE_GCD_SKILL = SimpleNamespace(key="fire", kind=SimpleNamespace(value="gcd"))
_FAKE_OGCD_SKILL = SimpleNamespace(key="ogcd_wait", kind=SimpleNamespace(value="ogcd"))


@pytest.mark.parametrize("scene_mode,initial_time", [("cache", None), ("none", None), ("cache", 0.0)])
def test_default_precast_replay_accepts_negative_scene_facts(tmp_path, scene_mode, initial_time):
    """真实会话、场景同步和预读首个技能贯通，不需要训练或模型推理。"""
    from dataclasses import asdict

    from ccg_models_replay.backends import PyTorchPolicyBackend

    from common.policy.config import ModelConfig
    from common.policy.data import DataSpec, ModelInputContract
    from common.policy.model import CausalPolicyModel
    from tests.training._common_fixtures import make_dataset, make_demo_pt

    source = make_demo_pt(tmp_path, ["fire_iii"], fight_id="precast")
    dataset = make_dataset([source], max_history=4, int_dtype=torch.int32, float_dtype=torch.float32)
    spec = DataSpec.from_dataset(dataset)
    vocab = SkillVocab.build_from_job_tag(spec.job_tag)
    contract = ModelInputContract.from_training(
        data_spec=spec, schema=dataset.schema, normalizer=dataset.normalizer, skill_vocab=vocab,
    )
    model_config = ModelConfig(
        d_model=8, n_layers=1, n_heads=2, num_kv_heads=1, ff_dim=16,
        dropout=0.0, context_capacity=17, history_reset_keep=4,
    )
    model = CausalPolicyModel(spec, model_config, vocab_size=vocab.size()).eval()
    checkpoint = tmp_path / "model.pt"
    torch.save({
        "data_spec": asdict(spec), "model_config": asdict(model_config),
        "input_contract": contract.to_dict(), "model_state_dict": model.state_dict(),
    }, checkpoint)
    backend = PyTorchPolicyBackend(checkpoint, device="cpu", use_kv_cache=False)
    config = AutoregressiveReplayConfig(
        checkpoint_path=checkpoint, output_path=tmp_path / "replay.md", scene_json_path=source,
        cache_dir=tmp_path / ".cache", cache_shard_size=512, cache_max_shards=2,
        model_context_capacity=17, max_history=4, max_steps=1, scene_duration_seconds=10.0,
        scene_mode=scene_mode, initial_time_seconds=initial_time, device="cpu", use_kv_cache=False,
    )
    assert config.initial_action == "fire_iii"
    with InProcessEngine(spec.job_tag, capacity=1) as engine, AutoregressiveReplaySession(
        config, backend=backend, engine=engine,
    ) as session:
        replay = AutoregressiveReplay(config, session=session)
        expected_start = -session.skill_book.get("fire_iii").cast_time if initial_time is None else initial_time
        # 复用同一会话再跑一遍，确保事实游标随负起点重置。
        for _ in range(2):
            result = replay.run()
            assert len(result.rows) == result.output_gcds == 1
            assert result.rows[0].forced and result.rows[0].action_key == "fire_iii"
            assert result.ppg > 0
            stats = session.state_machine.statistics()
            assert stats["action_history_count"] == 1
            canonical = session.state_machine.observe_at(
                stats["timestamp"], format="vector", next_observation_timestamp=stats["timestamp"],
            ).context
            history = canonical["state_history_context"]
            request_time = history["player_state_feature_keys"].index("request_state.time_seconds")
            assert history["tokens"][0]["player_state"][request_time] == pytest.approx(expected_start)
        assert backend.metrics().calls == 0


class _FakeBackend:
    """最小绝对时间后端桩：驱动回放的 observe/submit/advance 接口。"""

    def __init__(self, state, skill):
        self.state = SimpleNamespace(**vars(state))
        self.state.ogcd_wait_boundary_pending = getattr(
            state,
            "ogcd_wait_boundary_pending",
            False,
        )
        self._skill = skill
        self.history = []

    def advance_to(self, timestamp):
        state = self.state
        seconds = float(timestamp) - float(state.time)
        self.state = SimpleNamespace(
            time=float(timestamp),
            gcd_remaining=max(0.0, state.gcd_remaining - seconds),
            downtime_remaining=0.0,
            natural_mp_tick_progress=0.0,
            cooldowns={},
            statuses={},
            dots={},
            fight_remaining=getattr(state, "fight_remaining", 600.0),
            ogcd_wait_boundary_pending=state.ogcd_wait_boundary_pending,
            gcd_index=getattr(state, "gcd_index", 0),
            current_gcd=2.5,
        )
        return SimpleNamespace(timestamp=float(timestamp), next_scheduled_event_time=None)

    def observe_at(self, timestamp, *, format="seconds", next_observation_timestamp=None):
        del next_observation_timestamp
        self.state.time = float(timestamp)
        if format == "vector":
            context = {"skill_history_context": list(self.history)}
        else:
            context = {
                "time_seconds": self.state.time,
                "gcd_index": getattr(self.state, "gcd_index", 0),
                "current_gcd_seconds": 2.5,
                "gcd_remaining_seconds": self.state.gcd_remaining,
                "fight_remaining_seconds": self.state.fight_remaining,
            }
        return SimpleNamespace(timestamp=self.state.time, context=context, next_scheduled_event_time=None)

    def submit_action(self, timestamp, action, **kwargs):
        del kwargs
        self.state.time = float(timestamp)
        if action == "fire":
            self.state.gcd_index = getattr(self.state, "gcd_index", 0) + 1
        self.history.append({"skill_key": action})
        return SimpleNamespace(
            accepted=True,
            queued=False,
            reason="",
            accepted_timestamp=float(timestamp),
            effect_timestamp=float(timestamp),
        )

    def record_policy_action(self, timestamp, action, next_observation_timestamp):
        del next_observation_timestamp
        self.state.time = float(timestamp)
        self.history.append({"skill_key": action})


def test_replay_device_rejects_unavailable_cuda(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        _resolve_device("cuda")


def test_replay_compiles_missing_cache_and_retries(monkeypatch, tmp_path):
    config = SimpleNamespace(
        scene_json_path=tmp_path / "scene.json",
        cache_dir=tmp_path / "cache",
        model_context_capacity=1024,
        cache_shard_size=768,
        cache_max_shards=24,
    )
    normalizer = SimpleNamespace(
        ensure_job_resources=lambda _job_tag: None,
        normalization_contract={"version": 1},
    )
    reader = object()
    load_calls = []
    compile_calls = []

    def fake_load(*args, **kwargs):
        load_calls.append((args, kwargs))
        return None if len(load_calls) == 1 else reader

    monkeypatch.setattr(replay_module, "load_raw_compiled_cache", fake_load)
    monkeypatch.setattr(
        replay_module,
        "precompile_raw_training_caches",
        lambda *args, **kwargs: compile_calls.append((args, kwargs)),
    )

    engine = object()
    action_space = replay_module.ActionSpace.from_job_tag("black_mage")
    vocab = SkillVocab.build_from_job_tag("black_mage")
    assert replay_module._load_replay_cache(
        config, "black_mage", normalizer, engine=engine, expected_action_space=action_space,
        expected_skill_vocab=vocab,
    ) is reader
    assert len(load_calls) == 2
    assert all(call[1]["expected_action_space"] == action_space for call in load_calls)
    assert compile_calls == [
        (
            ([config.scene_json_path],),
            {
                "job_tag": "black_mage",
                "normalizer": normalizer,
                "expected_action_space": action_space,
                "expected_skill_vocab": vocab,
                "int_dtype": torch.int32,
                "float_dtype": torch.float32,
                "cache_dir": config.cache_dir,
                "shard_size": 768,
                "max_workers": 1,
                "max_shards": 24,
                "engine": engine,
            },
        )
    ]


def test_replay_cache_store_reuses_reader_for_unchanged_scene(monkeypatch, tmp_path):
    source_path = tmp_path / "scene.json"
    source_path.write_text("{}", encoding="utf-8", newline="\n")
    config = SimpleNamespace(
        scene_json_path=source_path,
        cache_dir=tmp_path / "cache",
        model_context_capacity=1024,
        cache_shard_size=768,
        cache_max_shards=24,
    )
    normalizer = SimpleNamespace(cache_signature={"version": 1})
    reader = object()
    load_calls = []

    monkeypatch.setattr(
        replay_module,
        "_load_replay_cache",
        lambda *args, **kwargs: load_calls.append((args, kwargs)) or reader,
    )

    store = ReplayCacheStore(max_shards=2)
    engine = object()
    action_space = replay_module.ActionSpace.from_job_tag("black_mage")
    vocab = SkillVocab.build_from_job_tag("black_mage")
    kwargs = {"job_tag": "black_mage", "normalizer": normalizer, "engine": engine,
              "expected_action_space": action_space, "expected_skill_vocab": vocab}
    assert store.load(config, **kwargs) is reader
    assert store.load(config, **kwargs) is reader
    assert len(load_calls) == 1
    assert load_calls[0][1]["shard_cache"] is store._shard_cache
    # 同一 source 的 reader 不能跨模型动作契约复用。
    changed = replace(action_space, action_is_gcd=(not action_space.action_is_gcd[0], *action_space.action_is_gcd[1:]))
    assert store.load(config, **{**kwargs, "expected_action_space": changed}) is reader
    assert len(load_calls) == 2
    assert load_calls[-1][1]["expected_action_space"] == changed
    # 完整词表发生变化时，即使输出动作未变，也必须重新校验 reader。
    entries = list(vocab)
    entries[0], entries[1] = (entries[0][0], entries[1][1]), (entries[1][0], entries[0][1])
    changed_vocab = SkillVocab.from_entries(entries)
    assert store.load(config, **{**kwargs, "expected_skill_vocab": changed_vocab}) is reader
    assert len(load_calls) == 3


def test_replay_session_reset_reinitializes_backend_and_state_machine():
    class FakeBackend:
        model_config = SimpleNamespace(context_capacity=33, history_reset_keep=8)
        input_device = torch.device("cpu")

        def __init__(self):
            self.cache_calls = []

        def configure_cache(self, enabled):
            self.cache_calls.append(bool(enabled))

    class FakeStateMachine:
        def __init__(self):
            self.init_calls = []
            self.close_calls = 0

        def init(self, **kwargs):
            self.init_calls.append(kwargs)

        def close(self):
            self.close_calls += 1

    session = object.__new__(AutoregressiveReplaySession)
    session.backend = FakeBackend()
    state_machine = session._state_machine = FakeStateMachine()
    session.data_spec = SimpleNamespace(job_tag="black_mage")
    session._closed = False
    config = SimpleNamespace(
        job_tag="black_mage",
        use_kv_cache=False,
        base_gcd=2.5,
        max_history=768,
    )

    session.reset(config)
    session.reset(config)

    assert session.backend.cache_calls == [False, False]
    assert session.state_machine.init_calls == [
        {"actual_base_gcd": 2.5, "max_history": None, "initial_timestamp": 0.0},
        {"actual_base_gcd": 2.5, "max_history": None, "initial_timestamp": 0.0},
    ]
    session.close()
    session.close()
    assert state_machine.close_calls == 1
    assert session._state_machine is None


def test_replay_reset_for_trajectory_resets_scene_provider_before_session():
    replay = object.__new__(AutoregressiveReplay)
    calls = []

    class FakeSceneProvider:
        def reset(self):
            calls.append("scene")

    class FakeSession:
        def reset(self, config, *, initial_timestamp):
            del config, initial_timestamp
            calls.append("session")

    replay.scene_provider = FakeSceneProvider()
    replay._session = FakeSession()
    replay.config = SimpleNamespace(use_kv_cache=True)
    replay._observe_state = lambda timestamp: calls.append(("observe", timestamp)) or timestamp

    assert replay._reset_for_trajectory(initial_timestamp=3.5) == 3.5
    assert calls == ["scene", "session", ("observe", 3.5)]


@pytest.fixture
def constructor_config(tmp_path):
    return AutoregressiveReplayConfig(
        checkpoint_path=None,
        output_path=tmp_path / "rollout.md",
        scene_json_path=tmp_path / "scene.json",
        cache_dir=tmp_path / "cache",
        model_context_capacity=33,
        cache_shard_size=4,
        cache_max_shards=2,
        scene_duration_seconds=10.0,
        job_tag="black_mage",
        use_kv_cache=False,
        scene_mode="empty",
        max_history=8,
    )


def test_replay_requires_session_before_loading_scene(constructor_config):
    config = replace(constructor_config, scene_duration_seconds=None)
    assert not config.scene_json_path.exists()
    with pytest.raises(ValueError, match="requires a shared session"):
        AutoregressiveReplay(config, session=None)


@pytest.mark.parametrize("use_kv_cache", [False, True])
def test_replay_uses_session_normalizer_for_batch_builder(monkeypatch, constructor_config, use_kv_cache):
    session_normalizer = object()
    schema = SimpleNamespace()
    reader = SimpleNamespace(
        job_tag="black_mage",
        schema=schema,
        skill_feature_names=("kind",),
    )

    class FakeInputSchema:
        def assert_compatible_with(self, other):
            assert other is schema

    input_contract = SimpleNamespace(
        schema=FakeInputSchema(),
    )

    class FakeBackend:
        input_device = torch.device("cpu")
        model_config = SimpleNamespace(context_capacity=33, history_reset_keep=8)

        def __init__(self):
            self.cache_calls = []

        def configure_cache(self, enabled):
            self.cache_calls.append(bool(enabled))

    backend = FakeBackend()
    session = SimpleNamespace(
        backend=backend,
        device=torch.device("cpu"),
        data_spec=SimpleNamespace(
            job_tag="black_mage",
            skill_feature_names=("kind",),
            action_keys=("fire",),
            action_is_gcd=(True,),
        ),
        input_contract=input_contract,
        vocab=object(),
        normalizer=session_normalizer,
        skill_book=object(),
        mp_tick_interval_seconds=None,
        state_machine=object(),
        load_reader=lambda _config: reader,
    )
    config = replace(constructor_config, use_kv_cache=use_kv_cache)
    captured = {}

    def fake_batch_builder(**kwargs):
        captured["batch_normalizer"] = kwargs["normalizer"]
        return object()

    monkeypatch.setattr(replay_module, "SceneTemplateProvider", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(replay_module, "LiveBatchBuilder", fake_batch_builder)

    AutoregressiveReplay(config, session=session)

    assert captured["batch_normalizer"] is session_normalizer
    assert backend.cache_calls == [use_kv_cache]


def test_replay_constructor_failure_keeps_session_ownership_with_caller(constructor_config):
    class FakeBackend:
        input_device = torch.device("cpu")

        def configure_cache(self, _enabled):
            return None

    class FakeSession:
        def __init__(self):
            self.backend = FakeBackend()
            self.device = torch.device("cpu")
            self.data_spec = SimpleNamespace(
                job_tag="black_mage",
                skill_feature_names=("kind",),
            )
            self.input_contract = SimpleNamespace()
            self.vocab = object()
            self.close_calls = 0

        def load_reader(self, _config):
            raise RuntimeError("cache load failed")

        def close(self):
            self.close_calls += 1

    config = constructor_config
    session = FakeSession()
    with pytest.raises(RuntimeError, match="cache load failed"):
        AutoregressiveReplay(config, session=session)

    assert session.close_calls == 0
    session.close()
    assert session.close_calls == 1


def test_replay_prediction_modes_and_result_helpers(monkeypatch, tmp_path):
    replay = object.__new__(AutoregressiveReplay)
    replay.device = torch.device("cpu")
    replay.precision = "float32"
    replay.config = SimpleNamespace(
        temperature=0.0,
        top_k=3,
        top_p=1.0,
        use_kv_cache=False,
        checkpoint_path=Path("checkpoint.pt"),
        scene_json_path=Path("scene.json"),
        max_history=8,
    )

    class FakeBatcher:
        @staticmethod
        def build(_state, *, max_history=None):
            return (
                {
                    "action_legal_mask": torch.tensor([[True, False, True]]),
                },
                ["first", "illegal", "third"],
            )

    class FakeBackend:
        name = "pytorch"
        source_path = Path("checkpoint.pt")
        execution_provider = "PyTorch:cpu"
        repetition = RepetitionConfig()

        @staticmethod
        def raw_logits(_batch, _action_keys):
            return torch.tensor([[1.0, 100.0, 2.0]])

        @staticmethod
        def metrics():
            return SimpleNamespace(to_dict=dict)

    replay.batcher = FakeBatcher()
    replay.backend = FakeBackend()
    row = replay._predict_row(SimpleNamespace(), gcd_step=2)
    assert row.action_key == "third"
    assert row.top_actions[0][0] == "third"
    assert row.top_actions[1][0] == "first"
    assert row.top_actions[2] == ("illegal", 100.0, 0.0, False)
    assert sum(probability for _, _, probability, legal in row.top_actions if legal) == pytest.approx(1.0)

    replay.config = SimpleNamespace(
        temperature=1.0,
        top_k=1,
        top_p=0.7,
        use_kv_cache=False,
        checkpoint_path=Path("checkpoint.pt"),
        scene_json_path=Path("scene.json"),
        max_history=8,
    )
    sampled_probabilities = []

    def fake_multinomial(probabilities, count, *, generator=None):
        sampled_probabilities.append(probabilities.clone())
        return torch.tensor([2])

    monkeypatch.setattr(torch, "multinomial", fake_multinomial)
    sampled = replay._predict_row(SimpleNamespace(), gcd_step=3, max_history=0)
    assert sampled.action_key == "third"
    assert torch.equal(sampled_probabilities[0], torch.tensor([0.0, 0.0, 1.0]))
    replay.batcher = SimpleNamespace(
        build=lambda _state, *, max_history=None: (
            {"action_legal_mask": torch.zeros((1, 3), dtype=torch.bool)},
            ["a", "b", "c"],
        )
    )
    with pytest.raises(RuntimeError, match="no legal action"):
        replay._predict_row(SimpleNamespace(), gcd_step=0)

    result = replay._build_result([row], history_limit=2, is_history_ablation=True)
    assert isinstance(result, ReplayResult)
    assert result.history_limit == 2
    assert result.is_history_ablation is True


def test_replay_waits_until_early_gcd_decision():
    replay = object.__new__(AutoregressiveReplay)
    replay._session = SimpleNamespace(reset=lambda _config, **_kwargs: None)
    replay.config = SimpleNamespace(
        initial_action=None,
        max_steps=2,
        max_gcds=1,
        use_kv_cache=False,
    )
    replay.scene_provider = None
    replay._mp_tick_interval_seconds = None
    replay.backend = SimpleNamespace(configure_cache=lambda _enabled: None)
    replay.skill_book = SimpleNamespace(
        get=lambda action_key: {
            "ogcd_wait": _FAKE_OGCD_SKILL,
            "fire": _FAKE_GCD_SKILL,
        }[action_key],
    )

    state = SimpleNamespace(
        time=0.0,
        gcd_remaining=1.0,
        fight_remaining=600.0,
        ogcd_wait_boundary_pending=False,
    )

    class ScriptedBackend:
        def __init__(self, initial_state):
            self.state = initial_state
            self.actions = []
            self.history = []

        def observe_at(self, timestamp, *, format="seconds", next_observation_timestamp=None):
            del next_observation_timestamp
            self.state.time = float(timestamp)
            context = (
                {"skill_history_context": list(self.history)}
                if format == "vector"
                else {
                    "time_seconds": self.state.time,
                    "gcd_index": 0,
                    "gcd_remaining_seconds": self.state.gcd_remaining,
                    "fight_remaining_seconds": self.state.fight_remaining,
                    "current_gcd_seconds": 2.5,
                }
            )
            return SimpleNamespace(
                timestamp=self.state.time,
                context=context,
                next_scheduled_event_time=None,
            )

        def submit_action(self, timestamp, action_key):
            self.actions.append((action_key, "submit"))
            self.state.time = float(timestamp)
            self.history.append({"skill_key": action_key})
            return SimpleNamespace(
                accepted=True,
                queued=False,
                reason="",
                accepted_timestamp=float(timestamp),
                effect_timestamp=float(timestamp),
            )

        def record_policy_action(self, timestamp, action_key, next_observation_timestamp):
            del next_observation_timestamp
            self.actions.append((action_key, "policy"))
            self.state.time = float(timestamp)
            self.history.append({"skill_key": action_key})

        def advance_to(self, timestamp):
            delta = float(timestamp) - float(self.state.time)
            self.state.time = float(timestamp)
            self.state.gcd_remaining = max(0.0, self.state.gcd_remaining - delta)
            return SimpleNamespace(timestamp=self.state.time, next_scheduled_event_time=None)

    replay._state_machine = ScriptedBackend(state)
    seen_restrictions = []

    def predict(_state, *, gcd_step):
        gcd_phase = _state.gcd_remaining <= 0.050001
        seen_restrictions.append(gcd_phase)
        if gcd_phase:
            return ReplayRow(gcd_step, "fire", 1.0, (("fire", 1.0, 1.0, True),))
        return ReplayRow(
            gcd_step,
            "ogcd_wait",
            1.0,
            (("ogcd_wait", 1.0, 1.0, True),),
        )

    replay._predict_row = predict
    rows, _snapshots, _final_state = replay._generate_full_trajectory()

    assert [row.action_key for row in rows] == ["ogcd_wait", "fire"]
    assert seen_restrictions == [False, True]


def test_top_p_keeps_minimum_probability_nucleus():
    probabilities = torch.tensor([0.5, 0.3, 0.2, 0.0])
    descending_order = torch.argsort(probabilities, descending=True)

    filtered = replay_module._apply_top_p(probabilities, descending_order, 0.75)

    assert torch.allclose(filtered, torch.tensor([0.625, 0.375, 0.0, 0.0]))
    assert replay_module._apply_top_p(probabilities, descending_order, 1.0) is probabilities


def test_replay_history_ablation_guards(monkeypatch, tmp_path):
    replay = object.__new__(AutoregressiveReplay)
    replay.config = SimpleNamespace(
        max_history=8,
        checkpoint_path=Path("checkpoint.pt"),
        scene_json_path=Path("scene.json"),
    )

    reference = ReplayRow(1, "a", 1.0, (("a", 0.0, 1.0, True),))
    markers = ({"token": "<dead/>", "timestamp": 0.0, "after_history_length": 0},)
    replay._generate_full_trajectory = lambda: (
        [reference],
        (ReplaySnapshot({"canonical": "x"}, reference, gcd_phase=False, history_markers=markers),),
        SimpleNamespace(),
    )
    seen_forbid_flags = []

    def predict_from_canonical(*_args, **kwargs):
        assert kwargs["gcd_phase"] is False
        assert kwargs["history_markers"] == markers
        seen_forbid_flags.append(kwargs["max_history"])
        return ReplayRow(1, "b", 0.5, (("b", 0.0, 0.5, True),))

    replay._predict_from_canonical = predict_from_canonical
    replay._build_result = lambda rows, **kwargs: (tuple(rows), kwargs)
    with pytest.raises(ValueError, match="at least one"):
        replay.run_history_ablation(())
    with pytest.raises(ValueError, match=">= 0"):
        replay.run_history_ablation((-1,))
    with pytest.raises(ValueError, match="unique"):
        replay.run_history_ablation((1, 1))
    results = replay.run_history_ablation((0, 2))
    assert len(results) == 3
    assert results[1][1]["history_limit"] == 0
    assert seen_forbid_flags == [0, 2]


def test_replay_event_timeline_advances_action_completion_and_gcd_window(cs_backend):
    replay = object.__new__(AutoregressiveReplay)
    replay.config = SimpleNamespace()
    replay.scene_provider = None
    replay._state_machine = cs_backend
    replay.skill_book = SimpleNamespace(
        get=lambda key: SimpleNamespace(
            key=key,
            kind=SimpleNamespace(value="gcd" if key == "fire_iii" else "ogcd"),
        )
    )
    cs_backend.init(initial_timestamp=0.0)
    initial = replay._observe_state(0.0)
    swiftcast_result = cs_backend.submit_action(0.0, "swiftcast")
    after_swiftcast = replay._advance_submitted_action(initial, "swiftcast", swiftcast_result)
    assert after_swiftcast.time == pytest.approx(0.1)

    gcd_result = cs_backend.submit_action(after_swiftcast.time, "fire_iii")
    after_gcd = replay._advance_submitted_action(
        replay._observe_state(after_swiftcast.time), "fire_iii", gcd_result
    )
    assert after_gcd.time == pytest.approx(0.15)
    assert after_gcd.gcd_remaining == pytest.approx(2.45)

    ogcd_result = cs_backend.submit_action(after_gcd.time, "amplifier")
    after_ogcd = replay._advance_submitted_action(
        replay._observe_state(after_gcd.time), "amplifier", ogcd_result
    )
    assert after_ogcd.time == pytest.approx(0.25)
    assert after_ogcd.gcd_remaining == pytest.approx(2.35)

    cs_backend.record_policy_action(after_ogcd.time, "ogcd_wait", 2.9)
    after_window = replay._advance_event_time(
        replay._observe_state(after_ogcd.time),
        after_ogcd.gcd_remaining,
        interrupt_on_scene_event=True,
    )
    assert after_window.time == pytest.approx(2.6)
    assert after_window.gcd_remaining == pytest.approx(0.0)


def test_replay_no_legal_candidate_waits_until_next_event_and_continues():
    replay = object.__new__(AutoregressiveReplay)
    replay._session = SimpleNamespace(reset=lambda _config, **_kwargs: None)
    replay.config = SimpleNamespace(
        initial_action=None,
        initial_time_seconds=None,
        max_steps=2,
        max_gcds=1,
        use_kv_cache=False,
    )
    replay.scene_provider = None
    replay._mp_tick_interval_seconds = 3.0
    replay.skill_book = SimpleNamespace(get=lambda _key: _FAKE_GCD_SKILL)

    initial_state = SimpleNamespace(
        time=0.0,
        gcd_remaining=0.5,
        downtime_remaining=0.0,
        natural_mp_tick_progress=0.0,
        cooldowns={},
        statuses={},
        dots={},
        fight_remaining=600.0,
    )
    replay._state_machine = _FakeBackend(initial_state, _FAKE_GCD_SKILL)
    replay.backend = SimpleNamespace(configure_cache=lambda _enabled: None)

    def predict(state, *, gcd_step):
        if state.gcd_remaining > 0.0:
            raise NoLegalActionError("locked")
        return ReplayRow(gcd_step, "fire", 1.0, (("fire", 1.0, 1.0, True),))

    replay._predict_row = predict
    rows, _snapshots, final_state = replay._generate_full_trajectory()

    assert [row.action_key for row in rows] == ["fire"]
    assert final_state.time == pytest.approx(0.55)


def test_replay_no_legal_candidate_reports_finished_fight():
    replay = object.__new__(AutoregressiveReplay)
    replay._session = SimpleNamespace(reset=lambda _config, **_kwargs: None)
    replay.config = SimpleNamespace(
        initial_action=None,
        max_steps=1,
        max_gcds=1,
        use_kv_cache=False,
    )
    replay.scene_provider = None
    replay._mp_tick_interval_seconds = 3.0

    state = SimpleNamespace(
        time=600.0,
        fight_remaining=0.0,
        gcd_remaining=0.0,
        downtime_remaining=0.0,
        natural_mp_tick_progress=3.0,  # mp tick 已完成，避免产生等待事件
        cooldowns={},
        statuses={},
        dots={},
    )
    replay._state_machine = _FakeBackend(state, _FAKE_GCD_SKILL)
    replay.backend = SimpleNamespace(configure_cache=lambda _enabled: None)
    replay._predict_row = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        NoLegalActionError("finished")
    )

    with pytest.raises(RuntimeError, match="no future time event"):
        replay._generate_full_trajectory()


def test_replay_rejects_unreached_max_gcd_target():
    replay = object.__new__(AutoregressiveReplay)
    replay._session = SimpleNamespace(reset=lambda _config, **_kwargs: None)
    replay.config = SimpleNamespace(
        initial_action=None,
        initial_time_seconds=None,
        max_steps=2,
        max_gcds=1,
        use_kv_cache=False,
    )
    replay.scene_provider = None
    replay._mp_tick_interval_seconds = 3.0
    replay.skill_book = SimpleNamespace(get=lambda _key: _FAKE_OGCD_SKILL)

    state = SimpleNamespace(
        time=0.0,
        fight_remaining=600.0,
        gcd_remaining=0.0,
        downtime_remaining=0.0,
        natural_mp_tick_progress=0.0,
        cooldowns={},
        statuses={},
        dots={},
    )
    replay._state_machine = _FakeBackend(state, _FAKE_OGCD_SKILL)
    replay.backend = SimpleNamespace(configure_cache=lambda _enabled: None)
    replay._predict_row = lambda *_args, **_kwargs: ReplayRow(
        0,
        "amplifier",
        1.0,
        (("amplifier", 0.0, 1.0, True),),
    )
    with pytest.raises(RuntimeError, match="did not reach requested GCD target"):
        replay._generate_full_trajectory()


def test_queue_and_replay_require_explicit_shared_owners(policy_config):
    from ccg_runtime.inprocess_backend import InProcessBackend

    policy, config = policy_config
    with pytest.raises(TypeError, match="engine"):
        InProcessBackend("black_mage")
    with pytest.raises(ValueError, match="shared engine"):
        InProcessBackend("black_mage", engine=None)
    with pytest.raises(TypeError, match="engine"):
        AutoregressiveReplaySession(config, backend=policy)
    with pytest.raises(ValueError, match="shared engine"):
        AutoregressiveReplaySession(config, backend=policy, engine=None)
    with pytest.raises(TypeError, match="session"):
        AutoregressiveReplay(config)
    with pytest.raises(ValueError, match="shared session"):
        AutoregressiveReplay(config, session=None)
    with InProcessEngine("black_mage", capacity=2) as engine:
        with engine.create_backend(max_history=4) as other:
            with AutoregressiveReplaySession(config, backend=policy, engine=engine) as session:
                assert session.state_machine.submit_action(0, "fire_iii").accepted
                assert engine.active_count == 2
            assert engine.active_count == 1
            assert other.submit_action(0, "blizzard_iii").accepted
        assert engine.active_count == 0
