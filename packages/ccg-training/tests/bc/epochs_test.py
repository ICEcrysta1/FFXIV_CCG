"""行为克隆监控的真实输入、输出复用与统计边界回归测试。"""

from __future__ import annotations

import pytest
from ccg_contracts.policy import ModelConfig
from ccg_contracts.repetition import RepetitionConfig
from ccg_contracts.training import ValuePreferenceConfig
from ccg_fixtures.model import TinyModel, make_batch, make_data_spec
from ccg_kernels.mtp.prediction import MultiTokenPrediction
from ccg_kernels.pytorch.backend import torch
from ccg_models.model import CausalPolicyModel
from ccg_training.bc import epochs
from ccg_training.bc.epochs import train_epoch, validate


class _ScalarRecorder:
    def __init__(self):
        self.values = []

    def add_scalar(self, tag, value, step):
        self.values.append((tag, value, step))


class _Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.outputs = []

    def forward(self, batch):
        count = batch["label_index"].shape[0]
        margin = torch.log(torch.expm1(torch.tensor(float(count))))
        logits = torch.stack((torch.zeros(count), self.weight * margin.expand(count)), dim=1)
        self.outputs.append(logits)
        return {
            "logits": logits,
            "top1_accuracy": self.weight.detach() * (count / 4),
            "top3_accuracy": self.weight.detach(),
        }


def _batches(*counts):
    return [{"label_index": torch.zeros(count, dtype=torch.long)} for count in counts]


def test_train_and_validation_epoch_metrics():
    model = TinyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0)
    batches = _batches(2)
    tensorboard_writer = _ScalarRecorder()
    train_metrics = train_epoch(
        model,
        batches,
        optimizer,
        scheduler,
        torch.device("cpu"),
        tensorboard_writer=tensorboard_writer,
        tensorboard_log_every_steps=1,
        global_step_offset=6,
    )
    validation_metrics = validate(
        model,
        batches,
        torch.device("cpu"),
    )
    assert train_metrics["top1_accuracy"] == pytest.approx(1.0)
    assert validation_metrics["top3_accuracy"] == pytest.approx(1.0)
    assert any(
        tag == "训练/记录区间/总损失" and step == 7
        for tag, _value, step in tensorboard_writer.values
    )


def test_validation_value_loss_counts_legal_pairs_across_batches(capsys):
    config = ValuePreferenceConfig(enabled=True, loss_weight=0.5, margin_scale=1.0)
    model, device = TinyModel(), torch.device("cpu")
    batch = {
        "label_index": torch.tensor([0, 1, 0]),
        "action_values": torch.tensor([[2.0, 1.0]] * 3),
        "action_legal_mask": torch.tensor([[True, True], [True, True], [True, False]]),
    }
    split = [{key: value[part] for key, value in batch.items()} for part in (slice(1), slice(1, None))]
    empty = validate(model, split[1:], device, value_preference=config)
    assert empty["value_preference_loss"] == 0
    assert empty["loss"] == empty["cross_entropy_loss"]
    whole = validate(model, [batch], device, value_preference=config)
    capsys.readouterr()
    metrics = validate(model, split, device, value_preference=config)
    assert metrics == pytest.approx(whole)
    assert metrics["value_preference_loss"] == pytest.approx(torch.log(torch.tensor(2.0)).item())
    assert metrics["loss"] == pytest.approx(metrics["cross_entropy_loss"] + 0.5 * metrics["value_preference_loss"])
    assert f'{metrics["loss"]:.4g}' in capsys.readouterr().err


def test_step_scalars_average_all_samples_in_interval_and_flush_partial_interval():
    model = _Policy()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    writer = _ScalarRecorder()
    train_epoch(
        model, _batches(3, 1, 2), optimizer, scheduler, torch.device("cpu"),
        tensorboard_writer=writer, tensorboard_log_every_steps=2, global_step_offset=8,
    )
    losses = [(value, step) for tag, value, step in writer.values if tag == "训练/记录区间/总损失"]
    assert [value for value, _ in losses] == pytest.approx([2.5, 2.0])
    assert [step for _, step in losses] == [10, 11]
    accuracies = [value for tag, value, _ in writer.values if tag == "训练/记录区间/Top-1准确率"]
    assert accuracies == pytest.approx([0.625, 0.5])


def test_step_learning_rate_is_the_rate_used_for_updates():
    model = _Policy()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 0.5 ** step)
    writer = _ScalarRecorder()
    train_epoch(
        model, _batches(3, 1), optimizer, scheduler, torch.device("cpu"),
        tensorboard_writer=writer, tensorboard_log_every_steps=2,
    )
    rates = [value for tag, value, _ in writer.values if tag == "训练/记录区间/本次更新学习率"]
    assert rates == pytest.approx([(0.2 * 3 + 0.1) / 4])
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.05)


def test_mtp_logs_raw_loss_and_applies_resumed_step_weight(capsys):
    class MTPPolicy(_Policy):
        def forward(self, batch):
            output = super().forward(batch)
            output["mtp_logits"] = output["logits"][:, None, :]
            return output

    model = MTPPolicy()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    scheduler.last_epoch = 3
    writer = _ScalarRecorder()
    batches = _batches(3, 1)
    for batch in batches:
        batch["mtp_targets"] = batch["label_index"][:, None]
    metrics = train_epoch(
        model, batches, optimizer, scheduler, torch.device("cpu"),
        mtp_schedule={3: 0.0, 4: 0.3}.__getitem__,
        tensorboard_writer=writer, tensorboard_log_every_steps=1,
    )
    assert "mtp_w" in capsys.readouterr().err
    assert metrics["mtp_loss"] == pytest.approx(2.5)
    assert metrics["mtp_weight"] == pytest.approx(0.3 / 4)
    assert metrics["loss"] == pytest.approx((3 * 3 + 1.3) / 4)
    assert [v for tag, v, _ in writer.values if tag == "训练/记录区间/MTP原始损失"] == pytest.approx([3, 1])
    assert [v for tag, v, _ in writer.values if tag == "训练/记录区间/MTP总权重"] == pytest.approx([0, 0.3])


@pytest.mark.parametrize("mtp", [False, True])
def test_skill_and_future_accuracies_count_valid_targets_per_interval_and_epoch(mtp, monkeypatch, capsys):
    spec = make_data_spec(
        num_actions=4, action_keys=("fire", "ice", "swiftcast", "ogcd_wait"),
        action_to_vocab_id=(1, 2, 3, 4), action_is_gcd=(True, True, False, False),
    )
    config = ModelConfig(d_model=16, n_layers=1, n_heads=2, ff_dim=32, dropout=0.0)
    model = CausalPolicyModel(spec, config, vocab_size=5)
    if mtp:
        model.mtp = MultiTokenPrediction(config, depth=2)

    # 主策略总是预测等待，各级未来动作排序固定为 0、1、2、3。
    def score(hidden):
        logits = torch.tensor([3.0, 2.0, 1.0, 0.0])
        return hidden[..., :4] * 0 + (logits.flip(0) if hidden.ndim == 2 else logits)

    monkeypatch.setattr(model, "compute_action_logits", score)
    batches = []
    for labels, targets in (
        ([0, 1, 2, 3], [[0, 3], [2, 0], [3, -100], [-100, -100]]),
        ([0], [[0, 1]]),
        ([3], [[-100, -100]]),
    ):
        batch = make_batch(spec, batch_size=len(labels))
        batch["label_index"] = torch.tensor(labels)
        if mtp:
            batch["mtp_targets"] = torch.tensor(targets)
        batches.append(batch)
    optimizer = torch.optim.SGD(model.parameters(), lr=0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    writer = _ScalarRecorder()
    train = train_epoch(
        model, batches, optimizer, scheduler, torch.device("cpu"), tensorboard_writer=writer,
        tensorboard_log_every_steps=2, mtp_schedule=(lambda _: 0.1) if mtp else None,
    )
    val = validate(model, batches, torch.device("cpu"))
    assert "mtp_loss" not in val
    for metrics in (train, val):
        assert metrics["top1_accuracy"] == pytest.approx(2 / 6)
        assert metrics["gcd_top1_accuracy"] == 0
        assert metrics["ogcd_top1_accuracy"] == pytest.approx(2 / 3)
        if mtp:
            assert metrics["mtp_1_top1_accuracy"] == pytest.approx(2 / 4)
            assert metrics["mtp_1_top3_accuracy"] == pytest.approx(3 / 4)
            assert metrics["mtp_2_top1_accuracy"] == pytest.approx(1 / 3)
            assert metrics["mtp_2_top3_accuracy"] == pytest.approx(2 / 3)
        else:
            assert not any(key.startswith("mtp_") for key in metrics)
    assert [v for tag, v, _ in writer.values if tag.endswith("/GCD Top-1准确率")] == [0]
    assert [v for tag, v, _ in writer.values if tag.endswith("/oGCD Top-1准确率")] == [0.5, 1.0]
    assert [v for tag, v, _ in writer.values if tag.endswith("/MTP第2级Top-1准确率")] == pytest.approx(
        [1 / 3] if mtp else []
    )
    summary = capsys.readouterr().err
    assert "GCD@1 0.00%" in summary
    assert "oGCD@1 66.67%" in summary
    assert ("MTP-2@3 66.67%" in summary) == mtp


def test_monitor_receives_encoded_batch_gradients_before_update_and_actual_outputs():
    model = _Policy()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    calls = []

    class Encoder:
        def encode(self, batch):
            encoded = {**batch, "encoded_marker": torch.tensor([17])}
            calls.append(("encode", encoded))
            return encoded

    class Monitor:
        def log_graph(self, batch):
            assert batch is calls[-1][1]
            assert batch["encoded_marker"].tolist() == [17]
            calls.append(("graph", batch))

        def log_gradients(self, global_step, grad_norm=None):
            assert model.weight.grad is not None
            assert model.weight.detach().item() == pytest.approx(1.0)
            assert grad_norm > 0
            calls.append(("gradient", global_step))

        def log_step(self, logits, *, global_step, labels=None):
            assert logits is model.outputs[-1]
            assert labels.tolist() == [0, 0]
            assert model.weight.detach().item() != pytest.approx(1.0)
            calls.append(("output", global_step))

    train_epoch(
        model, _batches(2), optimizer, scheduler, torch.device("cpu"),
        tensorboard_monitor=Monitor(), global_step_offset=6, context_encoder=Encoder(),
    )
    assert [name for name, _ in calls] == ["encode", "graph", "gradient", "output"]
    assert calls[-2:] == [("gradient", 7), ("output", 7)]
    assert len(model.outputs) == 1


def test_validation_monitor_collects_each_real_batch_and_ends_at_training_step():
    model = _Policy()
    observed = []

    class Monitor:
        def begin_validation(self):
            observed.append("begin")

        def update_validation(self, logits, labels):
            assert logits is model.outputs[-1]
            observed.append(labels.shape[0])

        def end_validation(self, *, global_step):
            observed.append(("end", global_step))

    validate(
        model, _batches(3, 1), torch.device("cpu"),
        tensorboard_monitor=Monitor(), global_step=29,
    )
    assert observed == ["begin", 3, 1, ("end", 29)]
    assert len(model.outputs) == 2


def test_invalid_direct_scalar_interval_is_rejected():
    model = _Policy()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    with pytest.raises(ValueError, match="tensorboard_log_every_steps must be >= 1"):
        train_epoch(
            model, _batches(1), optimizer, scheduler, torch.device("cpu"),
            tensorboard_writer=_ScalarRecorder(), tensorboard_log_every_steps=0,
        )


@pytest.mark.parametrize("train", (True, False))
def test_epoch_metrics_keep_sample_weighting_and_prepare_repetition(train, monkeypatch):
    class Policy(torch.nn.Module):
        repetition = RepetitionConfig("blacklist", ("a",), 1.0)

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, batch):
            assert "repetition_penalty_mask" in batch
            count = batch["label_index"].shape[0]
            margin = torch.log(torch.expm1(torch.tensor(float(count))))
            logits = torch.stack((
                torch.zeros(count),
                self.weight * margin.expand(count),
            ), dim=1)
            return {"logits": logits, "top1_accuracy": self.weight.detach() * (count / 4), "top3_accuracy": self.weight.detach()}

    def reject_item(*_args, **_kwargs):
        pytest.fail("epoch must not read individual device scalars")

    model = Policy()
    optimizer = torch.optim.SGD(model.parameters(), lr=0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    batches = [{"label_index": torch.zeros(count, dtype=torch.long),
                "action_legal_mask": torch.ones((count, 2), dtype=torch.bool)} for count in (3, 1)]
    monkeypatch.setattr(torch.Tensor, "item", reject_item)
    if train:
        metrics = epochs.train_epoch(model, batches, optimizer, scheduler, torch.device("cpu"))
    else:
        metrics = epochs.validate(model, batches, torch.device("cpu"))
    assert metrics == pytest.approx({"loss": 2.5, "cross_entropy_loss": 2.5, "value_preference_loss": 0.0, "top1_accuracy": 0.625, "top3_accuracy": 1.0})
