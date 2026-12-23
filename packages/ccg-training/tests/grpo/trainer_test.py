"""GRPO 调度、热启动、监控与资源释放。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from ccg_config.json import write_json
from ccg_contracts.action_space import ActionSpace
from ccg_contracts.data_spec import DataSpec
from ccg_contracts.optimizer import OptimizerConfig
from ccg_contracts.policy import ModelConfig, PolicyRunConfig
from ccg_fixtures.grpo import TinyPolicy, make_decision, make_rollout_contract
from ccg_kernels.adamw.optimizer import build_adamw
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.serialization import write_pt
from ccg_training.grpo import trainer
from ccg_training.grpo.config import GrpoConfig
from ccg_training.optimizer import build_optimizer


def test_grpo_import_does_not_require_pretraining_package():
    script = """
import sys
import ccg_cli.grpo
import ccg_training.grpo.trainer
assert "ccg_training.bc" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def _run_grpo_with_backend(
    monkeypatch,
    tmp_path,
    *,
    config: PolicyRunConfig,
    checkpoint_path: Path,
    checkpoint_payload,
    run_output_dir: Path | None = None,
    capture_output: dict[str, object] | None = None,
    tensorboard_writer=None,
):
    """用轻量后端执行训练入口，捕获输出目录和回放会话。"""
    scene_path = tmp_path / "scene.json"
    write_json(scene_path, {})
    prepared_actions = []
    monkeypatch.setattr(
        trainer.ReplayCacheStore, "prepare",
        lambda *_a, **kwargs: prepared_actions.append(kwargs["expected_action_space"]),
    )
    captured = capture_output if capture_output is not None else {}
    captured["sessions"] = []
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_payload = {**checkpoint_payload, "model_variant": config.model_variant}
    write_pt(checkpoint_path, checkpoint_payload)

    model = torch.nn.Linear(1, 1)
    model.config = config.model
    contract = make_rollout_contract()
    backend = SimpleNamespace(
        model=model,
        input_contract=contract,
        data_spec=DataSpec.from_dict(contract.data_spec),
        repetition=SimpleNamespace(),
        checkpoint=checkpoint_payload,
    )

    class FakeSession:
        def __init__(self, _replay_config, *, backend, cache_store, engine):
            self.close_calls = 0
            captured["sessions"].append(self)

        def close(self):
            self.close_calls += 1

    monkeypatch.setattr(trainer, "PyTorchPolicyBackend", lambda *_a, **_k: backend)
    monkeypatch.setattr(trainer, "AutoregressiveReplaySession", FakeSession)
    monkeypatch.setattr(
        trainer, "create_tensorboard_writer",
        lambda _tensorboard_config, output_dir, **_kwargs: (
            captured.update(tensorboard_output_dir=Path(output_dir)) or tensorboard_writer
        ),
    )
    monkeypatch.setattr(
        trainer, "resolve_policy_cache_dir",
        lambda _job_tag: tmp_path / "cache",
    )
    monkeypatch.setattr(
        trainer, "resolve_policy_grpo_dir",
        lambda _job_tag: tmp_path / "grpo",
    )
    monkeypatch.setattr(
        trainer, "_run_scene_rollout",
        lambda *_a, **_k: (
            SimpleNamespace(pps=1.0 if _k["record_decisions"] else 0.75),
            (make_decision(history_length=0, scene_length=0, action_index=0),),
        ),
    )

    def fake_update(*_args, **kwargs):
        captured["update_monitor"] = kwargs.get("tensorboard_monitor")
        return {
            **{name: 0.25 for name in (
                "loss", "policy_loss", "kl", "entropy", "clip_fraction", "mean_ratio",
            )},
            "optimizer_updates": 2.0,
        }

    monkeypatch.setattr(trainer, "_update_policy", fake_update)
    result = trainer.run_grpo_training(
        config,
        grpo=GrpoConfig(group_size=2, max_iterations=1),
        checkpoint_path=checkpoint_path,
        raw_paths=(scene_path,),
        output_dir=run_output_dir,
        device_name="cpu",
    )
    assert prepared_actions
    expected_actions = ActionSpace.from_data_spec(backend.data_spec)
    assert all(space == expected_actions for space in prepared_actions)
    return result["output_dir"]


@pytest.mark.parametrize("finish_failure", [False, True])
def test_grpo_run_monitors_rollouts_and_closes_writer_after_finish(monkeypatch, tmp_path, finish_failure):
    config = PolicyRunConfig(
        raw_data_dir=tmp_path / "raw",
        output_dir=tmp_path / "output",
        job_tag="black_mage",
        model_variant="artzip",
    )
    capture = {}

    class WriterRecorder:
        log_dir = str(tmp_path / "tensorboard")

        def __init__(self):
            self.closed = False

        def add_scalar(self, *_args):
            pass

        def close(self):
            self.closed = True

    class MonitorRecorder:
        instance = None

        def __init__(self, writer, tensorboard_config, *, model, vocab, metadata):
            MonitorRecorder.instance = self
            self.metadata = metadata
            self.rollout = None
            self.epoch_step = None
            self.final_metrics = None

        def log_distributions(self, values, *, global_step, prefix):
            self.rollout = (values, global_step, prefix)

        def log_epoch(self, *, global_step):
            self.epoch_step = global_step

        def finish(self, metrics, *, global_step):
            self.final_metrics = (metrics, global_step)
            if finish_failure:
                raise RuntimeError("hparams write failure")

    writer = WriterRecorder()
    monkeypatch.setattr(trainer, "TensorBoardMonitor", MonitorRecorder)

    def run():
        return _run_grpo_with_backend(
            monkeypatch,
            tmp_path,
            config=config,
            checkpoint_path=tmp_path / "checkpoint.pt",
            checkpoint_payload={},
            capture_output=capture,
            tensorboard_writer=writer,
        )

    if finish_failure:
        with pytest.raises(RuntimeError, match="hparams write failure"):
            run()
    else:
        run()
        assert capture["update_monitor"] is MonitorRecorder.instance
    monitor = MonitorRecorder.instance
    assert monitor.metadata["stage"] == "grpo"
    values, step, prefix = monitor.rollout
    assert prefix == "grpo/rollout" and step == 2
    assert values["sample_pps"] == [1.0, 1.0]
    assert values["greedy_pps_before"] == [0.75]
    assert values["reward_delta"] == [0.25, 0.25]
    assert values["decision_count"] == [1, 1]
    assert monitor.epoch_step == 2
    metrics, step = monitor.final_metrics
    assert metrics["grpo/iteration/loss"] == 0.25 and step == 2
    assert metrics["grpo/best_greedy_pps"] == 0.75
    assert writer.closed


def test_grpo_tensorboard_root_uses_model_output_when_run_output_is_overridden(
    monkeypatch,
    tmp_path,
):
    config = PolicyRunConfig(
        raw_data_dir=tmp_path / "raw",
        output_dir=tmp_path / "artifacts" / "checkpoints" / "black_mage" / "artzip_bc",
        job_tag="black_mage",
        model_variant="artzip",
    )
    capture: dict[str, object] = {}

    _run_grpo_with_backend(
        monkeypatch,
        tmp_path,
        config=config,
        checkpoint_path=tmp_path / "checkpoint.pt",
        checkpoint_payload={},
        run_output_dir=tmp_path / "custom-output" / "grpo-run",
        capture_output=capture,
    )

    assert capture["tensorboard_output_dir"] == config.output_dir


def test_grpo_hotstart_output_dir_derives_from_config_not_checkpoint_location(
    monkeypatch,
    tmp_path,
):
    """GRPO checkpoint 热启动按模型 YAML 的 output_dir 派生新 run 目录。"""
    config = PolicyRunConfig(
        raw_data_dir=tmp_path / "raw",
        output_dir=tmp_path / "artifacts" / "checkpoints" / "bc_run",
        job_tag="black_mage",
        model_variant="artzip",
    )
    # 来源 checkpoint 故意放在项目配置目录之外，验证不会把新 run 写到那里。
    external_dir = tmp_path / "external-run"
    external_dir.mkdir()
    checkpoint_path = external_dir / "iteration_010.pt"
    output_dir = _run_grpo_with_backend(
        monkeypatch,
        tmp_path,
        config=config,
        checkpoint_path=checkpoint_path,
        checkpoint_payload={"grpo_checkpoint": True},
    )

    expected = tmp_path / "artifacts" / "checkpoints" / "bc_run_grpo_hotstart"
    assert output_dir == expected
    assert {path.name for path in expected.glob("*.pt")} == {
        "iteration_001.pt", "latest.pt", "best.pt", "final.pt",
    }
    assert list(external_dir.iterdir()) == [checkpoint_path]


def test_grpo_hotstart_output_dir_never_nests_repeated_hotstart_suffixes(
    monkeypatch,
    tmp_path,
):
    """重复热启动只在同一基础目录上追加从 `_001` 起的编号，不出现 `_hotstart_hotstart`。"""
    config = PolicyRunConfig(
        raw_data_dir=tmp_path / "raw",
        output_dir=tmp_path / "artifacts" / "checkpoints" / "bc_run",
        job_tag="black_mage",
        model_variant="artzip",
    )
    base = tmp_path / "artifacts" / "checkpoints"
    (base / "bc_run_grpo_hotstart").mkdir(parents=True)
    (base / "bc_run_grpo_hotstart_001").mkdir(parents=True)
    checkpoint_path = base / "bc_run_grpo" / "iteration_010.pt"
    checkpoint_path.parent.mkdir(parents=True)

    output_dir = _run_grpo_with_backend(
        monkeypatch,
        tmp_path,
        config=config,
        checkpoint_path=checkpoint_path,
        checkpoint_payload={"grpo_checkpoint": True},
    )

    assert output_dir == base / "bc_run_grpo_hotstart_002"


def test_grpo_training_closes_replay_session_on_outer_failure(monkeypatch, tmp_path):
    captured = {}

    def fail_after_sampling(*_args, **_kwargs):
        raise RuntimeError("stop after sampling")

    monkeypatch.setattr(trainer, "compute_baseline_relative_advantages", fail_after_sampling)
    with pytest.raises(RuntimeError, match="stop after sampling"):
        _run_grpo_with_backend(
            monkeypatch, tmp_path,
            config=PolicyRunConfig(
                raw_data_dir=tmp_path / "raw", output_dir=tmp_path / "output",
                job_tag="black_mage", model_variant="artzip",
            ),
            checkpoint_path=tmp_path / "checkpoint.pt",
            checkpoint_payload={},
            capture_output=captured,
        )
    assert captured["sessions"]
    assert all(session.close_calls == 1 for session in captured["sessions"])


@pytest.mark.parametrize("name", ["adamw", "muon"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_grpo_training_builds_its_own_optimizer_and_closes_engine(tmp_path, monkeypatch, name, dtype):
    """正式入口使用 GRPO 参数建真实优化器，setup 中止时仍关闭共享引擎。"""
    config = PolicyRunConfig(
        raw_data_dir=tmp_path,
        output_dir=tmp_path / "output",
        job_tag="black_mage",
        model=ModelConfig(d_model=4, n_heads=2, n_layers=1, ff_dim=8),
    )
    grpo = GrpoConfig(
        optimizer=OptimizerConfig(name=name, momentum=0.8, ns_steps=3),
        learning_rate=3e-5,
        weight_decay=0.04,
    )
    model = TinyPolicy().to(dtype=dtype)
    model.config = config.model
    # 来源 checkpoint 故意声明相反算法及不同 LR/WD，热启动不能复用其优化器配置。
    checkpoint = {
        "run_config": {
            "optimizer": {"name": "adamw" if name == "muon" else "muon"},
            "learning_rate": 0.2,
            "weight_decay": 0.4,
        },
    }
    checkpoint_path = tmp_path / "source.pt"
    write_pt(checkpoint_path, checkpoint)
    scene_path = tmp_path / "scene.json"
    write_json(scene_path, {})
    backend = SimpleNamespace(
        model=model,
        data_spec=SimpleNamespace(job_tag="black_mage", num_actions=2),
        input_contract=object(),
        checkpoint=checkpoint,
    )
    captured = {}

    class FakeSession:
        def __init__(self, *_args, **_kwargs):
            captured["close_count"] = 0

        def close(self):
            captured["close_count"] += 1

    class SetupComplete(Exception):
        """创建优化器后主动停止，不进入状态机或 rollout。"""

    def spy_builder(actual_model, optimizer_config, *, learning_rate, weight_decay):
        assert actual_model is model
        assert optimizer_config is grpo.optimizer
        assert learning_rate == grpo.learning_rate
        assert weight_decay == grpo.weight_decay
        optimizer = build_optimizer(
            actual_model, optimizer_config, learning_rate=learning_rate, weight_decay=weight_decay,
        )
        captured["optimizer"] = optimizer
        raise SetupComplete

    monkeypatch.setattr(trainer, "PyTorchPolicyBackend", lambda *_args, **_kwargs: backend)
    monkeypatch.setattr("ccg_models_replay.parallel.InProcessEngine", FakeSession)
    monkeypatch.setattr(trainer, "create_tensorboard_writer", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(trainer, "resolve_policy_cache_dir", lambda _job: tmp_path / "cache")
    monkeypatch.setattr(trainer, "build_optimizer", spy_builder)

    with pytest.raises(SetupComplete):
        trainer.run_grpo_training(
            config, grpo=grpo, checkpoint_path=checkpoint_path,
            raw_paths=(scene_path,), device_name="cpu",
        )

    optimizer = captured["optimizer"]
    assert captured["close_count"] == 1
    assert all(group["lr"] == grpo.learning_rate for group in optimizer.param_groups)
    assert all(group["weight_decay"] == grpo.weight_decay for group in optimizer.param_groups)
    if dtype == torch.bfloat16:
        assert optimizer.state_dict()["format"] == "fp32_master_v1"
        assert all(parameter.dtype == torch.float32 for group in optimizer.param_groups for parameter in group["params"])
    elif name == "adamw":
        expected = build_adamw(model, learning_rate=grpo.learning_rate, weight_decay=grpo.weight_decay)
        assert type(optimizer) is type(expected)
    if name == "muon":
        assert [group["optimizer_name"] for group in optimizer.param_groups] == ["muon", "adamw"]
        assert optimizer.param_groups[0]["momentum"] == grpo.optimizer.momentum
        assert optimizer.param_groups[0]["ns_steps"] == grpo.optimizer.ns_steps
