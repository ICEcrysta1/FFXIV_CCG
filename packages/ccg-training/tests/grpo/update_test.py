"""GRPO 变长合批、损失、策略更新与监控。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from ccg_contracts.repetition import RepetitionConfig
from ccg_fixtures.grpo import make_decision, make_rollout_contract
from ccg_kernels.pytorch.backend import torch
from ccg_training.grpo.config import GrpoConfig
from ccg_training.grpo.storage import GrpoRolloutStore
from ccg_training.grpo.update import (
    _update_policy,
    collate_grpo_decisions,
    compute_grpo_loss,
)


class _ToyPolicy(torch.nn.Module):
    """损失测试共用可求导 logits，并记录真实前向次数。"""

    def __init__(self, logits=(0.0, 0.0, 0.0)):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.tensor(logits))
        self.forward_count = 0

    def forward(self, batch):
        self.forward_count += 1
        return {"logits": self.logits.unsqueeze(0).expand(batch["action_legal_mask"].shape[0], -1)}


def _store_decisions(tmp_path, decisions, advantages):
    """将每条决策作为独立轨迹落盘，保留逐决策的测试优势。"""
    store = GrpoRolloutStore(
        tmp_path / "grpo", input_contract=make_rollout_contract(), iteration=1,
        run_id="decisions",
    )
    for index, (decision, advantage) in enumerate(zip(decisions, advantages, strict=True)):
        store.write_trajectory(
            scene_json_path=tmp_path / f"scene-{index}.json",
            decisions=(decision,), ppg=float(advantage), greedy_ppg=0.0,
            reward=float(advantage),
        )
    store.set_advantages(advantages)
    return store


def test_collate_grpo_decisions_right_pads_scene_and_history():
    batch = collate_grpo_decisions(
        (
            make_decision(history_length=1, scene_length=2, action_index=0, dead_positions=(0, 1, 1)),
            make_decision(history_length=3, scene_length=0, action_index=1, dead_positions=(2,)),
        )
    )

    assert batch["scene_vectors"].shape == (2, 2, 3)
    assert batch["scene_mask"].tolist() == [[True, True], [False, False]]
    assert batch["history_skill_ids"].shape == (2, 3)
    assert batch["history_mask"].tolist() == [[True, False, False], [True, True, True]]
    assert batch["history_dead_positions"].tolist() == [[0, 1, 1], [2, 0, 0]]
    assert batch["history_dead_mask"].tolist() == [[True, True, True], [True, False, False]]
    assert batch["history_state_null_mask"].tolist() == [
        [[False, False, False], [True, True, True], [True, True, True]],
        [[False, False, False], [False, False, False], [False, False, False]],
    ]
    assert batch["action_legal_mask"].shape == (2, 3)


def test_collate_grpo_decisions_preserves_all_empty_sequences():
    batch = collate_grpo_decisions((
        make_decision(history_length=0, scene_length=0, action_index=0),
        make_decision(history_length=0, scene_length=0, action_index=1),
    ))
    assert batch["history_skill_ids"].shape == (2, 0)
    assert batch["history_state_null_mask"].shape == (2, 0, 3)
    assert batch["history_state_null_mask"].dtype == torch.bool
    assert batch["scene_vectors"].shape == (2, 0, 3)
    assert batch["scene_mask"].shape == (2, 0)


def test_compute_grpo_loss_is_finite_and_differentiable(monkeypatch):
    policy = _ToyPolicy()
    batch = collate_grpo_decisions(
        (
            make_decision(history_length=0, scene_length=0, action_index=0),
            make_decision(history_length=1, scene_length=1, action_index=1),
        )
    )
    grpo = GrpoConfig(
        group_size=2,
        max_iterations=1,
        minibatch_size=2,
    )
    with monkeypatch.context() as guard:
        guard.setattr(
            torch.Tensor, "item",
            lambda *_args, **_kwargs: pytest.fail("GRPO loss must not synchronize scalar metrics"),
        )
        loss, metrics = compute_grpo_loss(
            policy,
            batch,
            action_indices=torch.tensor([0, 1]),
            old_logprobs=torch.tensor([-1.0986122886681098, -1.0986122886681098]),
            advantages=torch.tensor([1.0, -1.0]),
            grpo=grpo,
            repetition=SimpleNamespace(enabled=False),
            device=torch.device("cpu"),
            precision="float32",
        )

    assert torch.isfinite(loss)
    assert metrics["kl"] == pytest.approx(0.0, abs=1e-6)
    assert all(isinstance(value, torch.Tensor) and not value.requires_grad for value in metrics.values())
    loss.backward()
    assert policy.logits.grad is not None
    assert torch.isfinite(policy.logits.grad).all()


@pytest.mark.parametrize("log_ratio", [-1e-4, -1e-5, 1e-5, 1e-4])
def test_compute_grpo_loss_preserves_near_zero_kl(log_ratio):
    """近零正负对数比的 KL 对齐双精度参考，且保留可用梯度。"""
    policy = _ToyPolicy()
    old_logprobs = torch.log(torch.tensor([1.0 / 3.0])) + log_ratio
    diagnostics = {}
    loss, metrics = compute_grpo_loss(
        policy,
        {"action_legal_mask": torch.ones((1, 3), dtype=torch.bool)},
        action_indices=torch.tensor([0]),
        old_logprobs=old_logprobs,
        advantages=torch.zeros(1),
        grpo=GrpoConfig(temperature=1.0, kl_coefficient=1.0),
        repetition=SimpleNamespace(enabled=False),
        device=torch.device("cpu"),
        precision="float32",
        diagnostics=diagnostics,
    )

    # 用实际 FP32 对数比构造双精度参考，排除输入量化误差。
    actual_log_ratio = (
        old_logprobs - torch.log(diagnostics["policy/selected_probability"])
    ).double()
    expected_kl = (torch.exp(actual_log_ratio) - actual_log_ratio - 1.0).mean()
    assert metrics["kl"] > 0.0
    torch.testing.assert_close(metrics["kl"].double(), expected_kl, rtol=0.01, atol=0.0)
    torch.testing.assert_close(loss.double(), expected_kl, rtol=0.01, atol=0.0)
    loss.backward()
    assert policy.logits.grad is not None
    assert torch.isfinite(policy.logits.grad).all()
    assert policy.logits.grad.abs().sum() > 0.0


def test_grpo_loss_diagnostics_reuse_forward_and_exclude_illegal_actions():
    policy = _ToyPolicy((0.5, 100.0, -0.5))
    batch = collate_grpo_decisions((
        make_decision(history_length=0, scene_length=0, action_index=0),
    ))
    batch["action_legal_mask"] = torch.tensor([[True, False, True]])
    diagnostics = {}
    loss, _metrics = compute_grpo_loss(
        policy,
        batch,
        action_indices=torch.tensor([0]),
        old_logprobs=torch.tensor([-0.5]),
        advantages=torch.ones(1),
        grpo=GrpoConfig(),
        repetition=SimpleNamespace(enabled=False),
        device=torch.device("cpu"),
        precision="float32",
        diagnostics=diagnostics,
    )

    assert policy.forward_count == 1
    assert diagnostics["policy/legal_logits"].tolist() == [0.5, -0.5]
    assert diagnostics["policy/legal_probabilities"].sum() == pytest.approx(1.0)
    assert diagnostics["rollout/action_index"].tolist() == [0]
    assert all(not value.requires_grad for value in diagnostics.values())
    loss.backward()
    assert torch.isfinite(policy.logits.grad).all()


def test_grpo_temperature_default_is_higher_and_increases_entropy():
    batch = collate_grpo_decisions(
        (make_decision(history_length=0, scene_length=0, action_index=0),)
    )
    policy = _ToyPolicy((4.0, 1.0, -1.0))

    def entropy_for(temperature: float) -> float:
        _, metrics = compute_grpo_loss(
            policy,
            batch,
            action_indices=torch.tensor([0]),
            old_logprobs=torch.tensor([-0.1]),
            advantages=torch.tensor([0.0]),
            grpo=GrpoConfig(
                temperature=temperature,
                max_iterations=1,
            ),
            repetition=SimpleNamespace(enabled=False),
            device=torch.device("cpu"),
            precision="float32",
        )
        return float(metrics["entropy"])

    assert entropy_for(GrpoConfig().temperature) > entropy_for(1.0)


def test_grpo_update_weights_metrics_by_decisions_and_defers_host_reads(monkeypatch, tmp_path):
    policy = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(policy.parameters(), lr=0)
    decisions = [make_decision(history_length=i, scene_length=i, action_index=0) for i in range(3)]
    store = _store_decisions(tmp_path, decisions, (1.0, 1.0, 1.0))
    config = GrpoConfig(minibatch_size=2, inner_updates=2)

    def loss_fn(model, batch, **kwargs):
        assert "repetition_penalty_mask" in batch
        size = batch["current_state_vectors"].shape[0]
        loss = model.weight.sum() * size
        return loss, {key: loss.detach() * 0 + size for key in ("loss", "policy_loss", "kl", "entropy", "clip_fraction", "mean_ratio")}

    monkeypatch.setattr("ccg_training.grpo.update.compute_grpo_loss", loss_fn)
    original_item = torch.Tensor.item

    def reject_metric_scalar_read(tensor, *args, **kwargs):
        # 磁盘输入校验会读取 CPU 整数历史游标；浮点训练指标仍须集中搬回 CPU。
        if tensor.device.type != "cpu" or tensor.dtype != torch.int64:
            pytest.fail("GRPO metrics must not call item")
        return original_item(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "item", reject_metric_scalar_read)
    metrics = _update_policy(
        policy, optimizer, None, store, grpo=config,
        repetition=RepetitionConfig("blacklist", ("fire_iii",), 1.0),
        device=torch.device("cpu"), precision="float32",
    )
    assert metrics.pop("optimizer_updates") == 4.0
    assert all(value == pytest.approx(5.0 / 3.0) for value in metrics.values())


def test_grpo_tensorboard_interval_uses_sample_weights_and_applied_learning_rate(monkeypatch, tmp_path):
    policy = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(policy.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    store = _store_decisions(
        tmp_path,
        [make_decision(history_length=0, scene_length=0, action_index=0) for _ in range(3)],
        (1.0, 1.0, 1.0),
    )

    def loss_fn(model, batch, **_kwargs):
        size = batch["current_state_vectors"].shape[0]
        loss = model.weight.sum() * 0.0 + size
        names = ("loss", "policy_loss", "kl", "entropy", "clip_fraction", "mean_ratio")
        return loss, {name: loss.detach() for name in names}

    class ScalarRecorder:
        def __init__(self):
            self.values = {}

        def add_scalar(self, tag, value, step):
            self.values[(tag, step)] = value

    writer = ScalarRecorder()
    monkeypatch.setattr("ccg_training.grpo.update.compute_grpo_loss", loss_fn)
    _update_policy(
        policy,
        optimizer,
        scheduler,
        store,
        grpo=GrpoConfig(minibatch_size=2, inner_updates=1),
        repetition=SimpleNamespace(enabled=False),
        device=torch.device("cpu"),
        precision="float32",
        tensorboard_writer=writer,
        tensorboard_log_every_steps=2,
        global_step_offset=4,
    )

    assert writer.values[("GRPO/优化更新/总损失", 6)] == pytest.approx(5.0 / 3.0)
    assert writer.values[("GRPO/优化更新/本次更新学习率", 6)] == pytest.approx(0.25 / 3.0)
    assert writer.values[("GRPO/优化更新/下次更新学习率", 6)] == pytest.approx(0.025)
    assert ("GRPO/优化更新/裁剪前梯度范数", 6) in writer.values


def test_grpo_monitor_reads_existing_forward_and_live_gradients(tmp_path):
    policy = _ToyPolicy()
    optimizer = torch.optim.SGD(policy.parameters(), lr=0.01)
    store = _store_decisions(
        tmp_path,
        [make_decision(history_length=0, scene_length=0, action_index=index) for index in range(2)],
        (1.0, -1.0),
    )

    class MonitorRecorder:
        def __init__(self):
            self.graph_batches = []
            self.output_steps = []
            self.gradient_steps = []
            self.distributions = []

        def should_log_histograms(self, step):
            return step == 1

        def log_graph(self, batch):
            self.graph_batches.append(batch)

        def log_gradients(self, step, grad_norm=None):
            assert policy.logits.grad is not None
            assert grad_norm is not None
            self.gradient_steps.append(step)

        def log_step(self, logits, *, global_step, prefix):
            assert not logits.requires_grad
            self.output_steps.append((global_step, prefix))

        def log_distributions(self, values, *, global_step, prefix):
            self.distributions.append((values, global_step, prefix))

    monitor = MonitorRecorder()
    metrics = _update_policy(
        policy,
        optimizer,
        None,
        store,
        grpo=GrpoConfig(minibatch_size=1, inner_updates=1),
        repetition=SimpleNamespace(enabled=False),
        device=torch.device("cpu"),
        precision="float32",
        tensorboard_monitor=monitor,
    )

    assert policy.forward_count == metrics["optimizer_updates"] == 2
    assert len(monitor.graph_batches) == 2
    assert monitor.gradient_steps == [1, 2]
    assert monitor.output_steps == [(1, "grpo/model")]
    values, step, prefix = monitor.distributions[0]
    assert step == 1 and prefix == "grpo/update"
    assert "policy/ratio" in values and "rollout/advantages" in values
    assert all(not value.requires_grad for value in values.values())
