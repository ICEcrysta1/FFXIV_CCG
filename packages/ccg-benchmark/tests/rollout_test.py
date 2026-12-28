"""通过正式 Benchmark 入口验证原生队列和战斗截止结算。"""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from ccg_benchmark import evaluation
from ccg_benchmark.rollout import OpeningRecovery
from ccg_benchmark.suite import BenchmarkCase, BenchmarkCategory, BenchmarkSuite
from ccg_contracts.action_space import ActionSpace
from ccg_contracts.output import ACTION_LEGAL_MASK_KEY
from ccg_contracts.scene import (
    TARGETABLE_WINDOW_CONTEXT_KEY,
    TARGETABLE_WINDOW_FEATURE_KEYS,
)
from ccg_kernels.pytorch.backend import torch
from ccg_runtime.engine.backend import InProcessEngine


@pytest.fixture
def policy(monkeypatch):
    class Inputs:
        def __init__(self):
            self.history_cursor = 0

        def build(self, canonical):
            assert canonical["history_start"] == self.history_cursor
            self.history_cursor = canonical["history_cursor"]
            return {"history_cursor": canonical["history_cursor"]}

    class Encoder:
        def __init__(self, _policy):
            pass

        def new_scene(self, _scene):
            return Inputs()

        def legal_actions(self, canonical):
            return canonical[ACTION_LEGAL_MASK_KEY]

        def collate(self, rows):
            return rows[0]

        def encode(self, batch):
            return batch

    @contextmanager
    def checked_engine(job_tag, *, capacity):
        with InProcessEngine(job_tag, capacity=capacity) as engine:
            try:
                yield engine
            finally:
                assert engine.active_count == 0

    monkeypatch.setattr(evaluation, "BenchmarkBatchEncoder", Encoder)
    monkeypatch.setattr(evaluation, "InProcessEngine", checked_engine)
    action_space, _ = ActionSpace.from_job_tag_with_vocab("black_mage")
    action_keys = action_space.action_keys
    scores = torch.zeros((1, len(action_keys)))
    # 高闪雷开场不合法，冰火切换取得触发后才应选中。
    scores[0, action_keys.index("high_thunder")] = 3
    scores[0, action_keys.index("fire_iii")] = 2
    scores[0, action_keys.index("ogcd_wait")] = 1
    spec = SimpleNamespace(job_tag="black_mage", action_keys=action_keys, action_is_gcd=action_space.action_is_gcd)
    return SimpleNamespace(data_spec=spec, new_trajectory=object, raw_logits=lambda _batch, **_kwargs: scores)


def _run_case(policy, duration, *, scene=None, opening=(), prepull=0.0, gcd=2.5):
    case = BenchmarkCase("case", duration, scene or {}, opening, prepull)
    suite = BenchmarkSuite(1, (BenchmarkCategory("test", "单场", 1, (case,)),), (gcd,))
    return evaluation.evaluate(policy, suite, batch_size=1).categories[0].cases[0]


@pytest.mark.parametrize("duration, potency", [(2.99, 0.0), (3.0, 290.0), (6.54, 440.0), (6.55, 500.0)])
def test_rollout_counts_direct_and_dot_potency_at_the_cutoff(policy, duration, potency):
    result = _run_case(policy, duration)
    assert result.total_potency == pytest.approx(potency)
    assert result.ppcd == pytest.approx(potency / duration * 2.5)
    assert result.opening_recovery is None


def test_rollout_with_no_legal_action_ends_before_next_event(policy):
    policy.raw_logits = lambda *_args, **_kwargs: pytest.fail("没有合法动作时不应调用模型")
    scene = {TARGETABLE_WINDOW_CONTEXT_KEY: {
        "feature_keys": TARGETABLE_WINDOW_FEATURE_KEYS,
        "tokens": [[0.0, 10.0, 10.0, 0.0, 0.0, 0.0, 0.0]],
    }}
    result = _run_case(policy, 2.0, scene=scene)
    assert result.total_potency == 0.0
    assert result.opening_recovery is None


@pytest.mark.parametrize("interrupt", [False, True])
def test_rollout_cases_reports_legal_decision_before_action_enters_history(policy, interrupt):
    cases = (BenchmarkCase("observed", 5.0, {}),)
    gcds = (2.0, 2.5)
    decisions = {gcd: [] for gcd in gcds}

    def record(case_index, gcd, timestamp, batch, selected_index):
        if interrupt:
            raise RuntimeError("observation interrupted")
        assert case_index == 0
        action = policy.data_spec.action_keys[selected_index]
        decisions[gcd].append((timestamp, batch["history_cursor"], action))

    if interrupt:
        with pytest.raises(RuntimeError, match="observation interrupted"):
            evaluation.rollout_cases(policy, cases, gcds, 16, on_decision=record)
        return

    rollout = evaluation.rollout_cases(policy, cases, gcds, 16, on_decision=record)
    assert rollout.batch_size == 2
    (results,) = rollout.results

    assert tuple(result.base_gcd_seconds for result in results) == gcds
    for observed in decisions.values():
        assert observed[0] == (0.0, 0, "fire_iii")
        assert observed[1][0] > 0.0
        assert observed[1][1] == 1


@pytest.mark.parametrize(("gcds", "batch_size", "error"), [
    ((), 1, "nonempty"),
    ((2.5, 2.5), 1, "duplicates"),
    ((2.5,), True, "BENCHMARK_BATCH_SIZE"),
    ((2.5,), 101, "BENCHMARK_BATCH_SIZE"),
])
def test_rollout_cases_validates_batch_and_gcds_before_starting(policy, gcds, batch_size, error):
    cases = (BenchmarkCase("validation", 5.0, {}),)
    with pytest.raises(ValueError, match=error):
        evaluation.rollout_cases(policy, cases, gcds, batch_size)


@pytest.mark.parametrize("prepull, potency", [(3.0, 290.0), (3.5, 0.0)])
@pytest.mark.parametrize("gcd", [2.00, 2.15, 2.30, 2.45, 2.50])
def test_rollout_preserves_native_prepull_and_scores_only_from_zero(policy, prepull, potency, gcd):
    policy.raw_logits = lambda *_args, **_kwargs: pytest.fail("截止前没有模型决策")
    result = _run_case(policy, 0.01, opening=("blizzard_iii",), prepull=prepull, gcd=gcd)
    assert result.total_potency == pytest.approx(potency)
    assert result.opening_recovery == {gcd: OpeningRecovery(0.01, 10000, 0, ())}


def test_rollout_hands_off_after_opening_and_records_settled_model_actions(policy):
    forward = policy.raw_logits
    cursors = []

    def raw_logits(batch, **kwargs):
        cursors.append(batch["history_cursor"])
        return forward(batch, **kwargs)

    policy.raw_logits = raw_logits
    result = _run_case(policy, 14.0, opening=("fire_iii", "high_thunder", "fire_iv"), prepull=3.0)
    assert result.opening_recovery is not None
    recovery = result.opening_recovery[2.5]
    assert min(cursors) == 3
    assert recovery.timestamp >= 5.0
    assert recovery.mp == 6400
    assert recovery.astral_soul == 1
    assert recovery.actions and all(action.timestamp >= recovery.timestamp for action in recovery.actions)
    assert all(action.action != "ogcd_wait" for action in recovery.actions)
    assert recovery.actions[0].preferred_action == "high_thunder"
    assert not recovery.actions[0].preferred_is_legal


@pytest.mark.parametrize("action, message", [
    ("fire_iii", "did not settle"),
    ("fire_iv", "was not executed"),
])
def test_rollout_rejects_unfinished_opening_and_releases_queue(policy, action, message):
    policy.raw_logits = lambda *_args, **_kwargs: pytest.fail("序列未完成时不得调用模型")
    with pytest.raises(RuntimeError, match=message):
        _run_case(policy, 1.0, opening=(action,))
