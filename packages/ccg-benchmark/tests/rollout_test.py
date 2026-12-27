"""使用原生队列验证合法动作和战斗截止结算。"""

from types import SimpleNamespace

import pytest
from ccg_benchmark import rollout as benchmark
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
        def __init__(self, _policy, _scene):
            self.history_cursor = 0

        def build(self, canonical):
            assert canonical["history_start"] == self.history_cursor
            self.history_cursor = canonical["history_cursor"]
            return {"history_cursor": canonical["history_cursor"]}, torch.tensor(
                [canonical[ACTION_LEGAL_MASK_KEY]], dtype=torch.bool,
            )

    monkeypatch.setattr(benchmark, "BenchmarkInputs", Inputs)
    monkeypatch.setattr(benchmark, "BenchmarkBatchEncoder", lambda _policy: SimpleNamespace(encode=lambda rows: rows[0]))
    action_space, _ = ActionSpace.from_job_tag_with_vocab("black_mage")
    action_keys = action_space.action_keys
    scores = torch.zeros((1, len(action_keys)))
    # 高闪雷开场不合法，冰火切换取得触发后才应选中。
    scores[0, action_keys.index("high_thunder")] = 3
    scores[0, action_keys.index("fire_iii")] = 2
    scores[0, action_keys.index("ogcd_wait")] = 1
    return SimpleNamespace(data_spec=action_space, new_trajectory=object, raw_logits=lambda _batch, **_kwargs: scores)


@pytest.mark.parametrize("duration, potency", [(2.99, 0.0), (3.0, 290.0), (6.54, 440.0), (6.55, 500.0)])
def test_rollout_counts_direct_and_dot_potency_at_the_cutoff(policy, duration, potency):
    with InProcessEngine("black_mage", capacity=1) as engine:
        result = benchmark.rollout(
            policy, engine, duration_seconds=duration, base_gcd_seconds=2.5, scene_context={},
        )
        assert result.total_potency == pytest.approx(potency)
        assert result.opening_recovery is None
        assert engine.active_count == 0


def test_rollout_with_no_legal_action_ends_before_next_event(policy):
    policy.raw_logits = lambda _batch: pytest.fail("没有合法动作时不应调用模型")
    scene = {TARGETABLE_WINDOW_CONTEXT_KEY: {
        "feature_keys": TARGETABLE_WINDOW_FEATURE_KEYS,
        "tokens": [[0.0, 10.0, 10.0, 0.0, 0.0, 0.0, 0.0]],
    }}
    with InProcessEngine("black_mage", capacity=1) as engine:
        result = benchmark.rollout(
            policy, engine, duration_seconds=2.0, base_gcd_seconds=2.5, scene_context=scene,
        )
        assert result.total_potency == 0.0
        assert result.opening_recovery is None
        assert engine.active_count == 0


@pytest.mark.parametrize("prepull, potency", [(3.0, 290.0), (3.5, 0.0)])
def test_rollout_preserves_native_prepull_and_scores_only_from_zero(policy, prepull, potency):
    policy.raw_logits = lambda _batch: pytest.fail("截止前没有模型决策")
    with InProcessEngine("black_mage", capacity=1) as engine:
        result = benchmark.rollout(
            policy, engine, duration_seconds=0.01, base_gcd_seconds=2.5, scene_context={},
            opening_actions=("blizzard_iii",), prepull_seconds=prepull,
        )
        assert result.total_potency == pytest.approx(potency)
        assert result.opening_recovery == benchmark.OpeningRecovery(0.01, 10000, 0, ())
        assert engine.active_count == 0


def test_rollout_hands_off_after_opening_and_records_settled_model_actions(policy):
    forward = policy.raw_logits
    cursors = []

    def raw_logits(batch, **kwargs):
        cursors.append(batch["history_cursor"])
        return forward(batch, **kwargs)

    policy.raw_logits = raw_logits
    with InProcessEngine("black_mage", capacity=1) as engine:
        result = benchmark.rollout(
            policy, engine, duration_seconds=14.0, base_gcd_seconds=2.5, scene_context={},
            opening_actions=("fire_iii", "high_thunder", "fire_iv"), prepull_seconds=3.0,
        )
        recovery = result.opening_recovery
        assert recovery is not None
        assert min(cursors) == 3
        assert recovery.timestamp >= 5.0
        assert recovery.mp == 6400
        assert recovery.astral_soul == 1
        assert recovery.actions and all(action.timestamp >= recovery.timestamp for action in recovery.actions)
        assert all(action.action != "ogcd_wait" for action in recovery.actions)
        assert recovery.actions[0].preferred_action == "high_thunder"
        assert not recovery.actions[0].preferred_is_legal
        assert engine.active_count == 0


@pytest.mark.parametrize("action, message", [
    ("fire_iii", "did not settle"),
    ("fire_iv", "was not executed"),
])
def test_rollout_rejects_unfinished_opening_and_releases_queue(policy, action, message):
    policy.raw_logits = lambda _batch: pytest.fail("序列未完成时不得调用模型")
    with InProcessEngine("black_mage", capacity=1) as engine:
        with pytest.raises(RuntimeError, match=message):
            benchmark.rollout(
                policy, engine, duration_seconds=1.0, base_gcd_seconds=2.5, scene_context={},
                opening_actions=(action,),
            )
        assert engine.active_count == 0
