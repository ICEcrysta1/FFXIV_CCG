"""GRPO 权重、词表、优化器和调度器的保存与回滚。"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace

import pytest
from ccg_config.versions import MUON_ADAMW_FORMAT
from ccg_contracts.optimizer import OptimizerConfig
from ccg_contracts.policy import ModelConfig, PolicyRunConfig
from ccg_fixtures.grpo import TinyPolicy
from ccg_fixtures.model import make_data_spec, make_input_contract
from ccg_kernels.adamw.optimizer import build_adamw
from ccg_kernels.pytorch.backend import nn, torch
from ccg_kernels.pytorch.serialization import safe_torch_load, write_pt
from ccg_models.checkpoint import ModelCheckpoint
from ccg_models.input_contract import ModelInputContract
from ccg_models.model import CausalPolicyModel
from ccg_training.grpo.checkpoint import (
    _restore_grpo_rollback_state,
    _save_grpo_checkpoint,
    _snapshot_optimizer_state,
)
from ccg_training.grpo.config import GrpoConfig
from ccg_training.optimizer import build_optimizer


def test_grpo_checkpoint_save_rejects_missing_model_variant(tmp_path):
    config = PolicyRunConfig(
        raw_data_dir=tmp_path,
        output_dir=tmp_path,
        job_tag=None,
    )

    with pytest.raises(
        ValueError,
        match="GRPO checkpoint model_variant must be configured",
    ):
        _save_grpo_checkpoint(
            tmp_path,
            model=None,
            optimizer=None,
            scheduler=None,
            iteration=1,
            is_best=False,
            config=config,
            grpo=GrpoConfig(),
            data_spec=None,
            input_contract=None,
            precision="float32",
            metrics={},
        )


def test_grpo_checkpoint_preserves_complete_input_vocab(tmp_path):
    spec = make_data_spec(num_actions=3, action_keys=("fire_iii", "fire_iv", "ogcd_wait"),
                          action_to_vocab_id=(1, 2, 4), action_is_gcd=(True, True, False))
    input_contract = replace(make_input_contract(spec, vocab_size=5),
                             skill_vocab_entries=((152, 1), (3577, 2), (900001, 3), (0, 4)))
    model_config = ModelConfig(d_model=8, n_layers=1, n_heads=2, num_kv_heads=1,
                               ff_dim=16, context_capacity=10, history_reset_keep=4, dropout=0.0)
    config = PolicyRunConfig(raw_data_dir=tmp_path / "raw", output_dir=tmp_path,
                           job_tag="black_mage", model_variant="artzip", model=model_config)
    model = CausalPolicyModel(spec, model_config, vocab_size=5)
    optimizer = build_adamw(model, learning_rate=0.001, weight_decay=0.01)
    path = tmp_path / "iteration_001.pt"
    _save_grpo_checkpoint(tmp_path, model=model, optimizer=optimizer, scheduler=None, iteration=1, is_best=False,
                          config=config, grpo=GrpoConfig(), data_spec=spec, input_contract=input_contract,
                          precision="float32", metrics={})
    assert {file.name for file in tmp_path.glob("*.pt")} == {"iteration_001.pt", "latest.pt"}
    payload = safe_torch_load(path)
    assert payload["run_config"]["raw_data_dir"] == str(config.raw_data_dir)
    assert payload["run_config"]["output_dir"] == str(config.output_dir)
    saved = ModelInputContract.from_checkpoint(payload)
    assert saved.create_skill_vocab().to_dict() == input_contract.create_skill_vocab().to_dict()
    checkpoint = ModelCheckpoint.from_mapping(payload)
    assert checkpoint.input_contract.skill_vocab_entries == input_contract.skill_vocab_entries
    assert checkpoint.load_model(parameter_dtype=torch.float32).input_encoder.skill_embed.num_embeddings == 5
    assert saved.create_skill_vocab().lookup(0) == 4
    assert saved.create_skill_vocab().lookup(900001) == 3


def _step(model, optimizer, scheduler, seed):
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.randn((2, 3, 4), generator=generator).to(next(model.parameters()).dtype)
    labels = torch.randint(2, (6,), generator=generator)
    optimizer.zero_grad(set_to_none=True)
    logits = model(inputs)
    nn.functional.cross_entropy(logits.reshape(-1, 2), labels).backward()
    optimizer.step()
    scheduler.step()


def _assert_state_equal(actual, expected):
    """递归比较嵌套原生状态，避免只看权重而漏掉第二套优化器动量。"""
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, Mapping):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            _assert_state_equal(actual[key], value)
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for actual_value, expected_value in zip(actual, expected, strict=True):
            _assert_state_equal(actual_value, expected_value)
    else:
        assert actual == expected


def _native_states(state):
    native = state.get("optimizer", state)
    if native.get("format") == MUON_ADAMW_FORMAT:
        return [native[name]["state"] for name in ("muon", "adamw")]
    return [native["state"]]


@pytest.mark.parametrize("source", ["disk", "first_iteration"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("name", ["adamw", "muon"])
def test_grpo_rollback_restores_optimizer_and_next_update(tmp_path, source, dtype, name):
    torch.manual_seed(113)
    model = TinyPolicy().to(dtype=dtype)
    baseline = deepcopy(model)
    grpo = GrpoConfig(
        optimizer=OptimizerConfig(name=name),
        learning_rate=0.01,
        weight_decay=0.02,
        warmup_steps=0,
    )
    optimizer = build_optimizer(
        model, grpo.optimizer, learning_rate=grpo.learning_rate, weight_decay=grpo.weight_decay,
    )
    baseline_optimizer = build_optimizer(
        baseline, grpo.optimizer, learning_rate=grpo.learning_rate, weight_decay=grpo.weight_decay,
    )
    schedule = lambda step: 1.0 / (step + 1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    baseline_scheduler = torch.optim.lr_scheduler.LambdaLR(baseline_optimizer, schedule)

    if source == "disk":
        # 后续轮次磁盘 checkpoint 已有两种优化器状态；首轮则从空状态回滚。
        for seed in (21, 22):
            _step(model, optimizer, scheduler, seed)
            _step(baseline, baseline_optimizer, baseline_scheduler, seed)
    expected_model = deepcopy(model.state_dict())
    expected_optimizer = _snapshot_optimizer_state(optimizer)
    expected_scheduler = deepcopy(scheduler.state_dict())
    for state in _native_states(expected_optimizer):
        assert bool(state) == (source == "disk")

    checkpoint_path = None
    if source == "disk":
        checkpoint_path = tmp_path / "latest.pt"
        write_pt(checkpoint_path, {
            "model_state_dict": expected_model,
            "optimizer_state_dict": expected_optimizer,
            "scheduler_state_dict": expected_scheduler,
        })

    for seed in (101, 102):
        _step(model, optimizer, scheduler, seed)
    assert scheduler.state_dict() != expected_scheduler
    assert any(
        not torch.equal(value, expected_model[name])
        for name, value in model.state_dict().items()
    )
    assert all(_native_states(optimizer.state_dict()))

    _restore_grpo_rollback_state(
        checkpoint_path=checkpoint_path,
        initial_model_state={} if source == "disk" else expected_model,
        initial_optimizer_state=None if source == "disk" else expected_optimizer,
        initial_scheduler_state=None if source == "disk" else expected_scheduler,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
    )
    _assert_state_equal(model.state_dict(), expected_model)
    _assert_state_equal(optimizer.state_dict(), expected_optimizer)
    _assert_state_equal(scheduler.state_dict(), expected_scheduler)

    # 实际重试更新必须与未发生失败的基线逐值相等，覆盖恢复后的分组引用与 LR。
    for seed in (31, 32):
        _step(model, optimizer, scheduler, seed)
        _step(baseline, baseline_optimizer, baseline_scheduler, seed)
        _assert_state_equal(model.state_dict(), baseline.state_dict())
        _assert_state_equal(optimizer.state_dict(), baseline_optimizer.state_dict())
        _assert_state_equal(scheduler.state_dict(), baseline_scheduler.state_dict())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 检查回滚快照设备")
def test_first_grpo_rollback_snapshot_copies_master_weights_to_cpu():
    model = TinyPolicy().to(device="cuda", dtype=torch.bfloat16)
    optimizer = build_optimizer(model, OptimizerConfig(), learning_rate=1e-6, weight_decay=0.0)
    snapshot = _snapshot_optimizer_state(optimizer)
    assert all(weight.device.type == "cpu" for weight in snapshot["master_weights"])
    before = snapshot["master_weights"][0].clone()
    optimizer.param_groups[0]["params"][0].add_(1)
    torch.testing.assert_close(snapshot["master_weights"][0], before, rtol=0, atol=0)
