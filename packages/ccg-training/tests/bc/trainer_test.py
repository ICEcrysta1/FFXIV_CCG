from __future__ import annotations

import logging
import random
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from ccg_contracts.data_spec import DataSpec
from ccg_contracts.policy import ModelConfig
from ccg_contracts.skill_vocab import SkillVocab
from ccg_contracts.tensorboard import TensorBoardConfig
from ccg_contracts.training import MTPConfig, RunConfig
from ccg_fixtures.model import (
    TinyModel,
    make_training_dataset,
)
from ccg_kernels.pytorch.backend import nn, torch
from ccg_kernels.pytorch.precision import model_dtype
from ccg_kernels.pytorch.serialization import write_pt
from ccg_models.input_contract import ModelInputContract
from ccg_models.precision import set_parameter_dtype
from ccg_training.bc import trainer


@pytest.mark.parametrize("seed", (0, 42, -7))
def test_seed_everything_seeds_python_cpu_and_available_cuda(seed):
    """默认生成器与同种子的独立生成器一致，覆盖所有可用 GPU。"""
    cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    devices = [torch.device("cpu"), *(torch.device("cuda", index) for index in cuda_devices)]
    python_state = random.getstate()
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            trainer._seed_everything(seed)
            assert random.random() == random.Random(seed).random()
            for device in devices:
                expected = torch.rand(8, device=device, generator=torch.Generator(device=device).manual_seed(seed))
                assert torch.equal(torch.rand(8, device=device), expected)
    finally:
        random.setstate(python_state)


def test_learning_rate_warmup_and_decay():
    assert trainer._lr_lambda(0, 2, 10) == pytest.approx(0.5)
    assert 0.0 <= trainer._lr_lambda(5, 2, 10) <= 1.0


@pytest.mark.parametrize(("warmup", "expected"), [
    (3, [0.0, 0.15, 0.3, 0.25, 0.15, 0.1]),
    (0, [0.3, 0.2, 0.1]),
    (1, [0.0, 0.3, 0.1]),
    (500, [0.0, 0.3, 0.1]),
    (500, [0.0, 0.1]),
    (500, [0.0]),
    (0, [0.3]),
])
def test_mtp_schedule_uses_actual_update_endpoints(warmup, expected):
    steps = len(expected)
    mtp = MTPConfig(enabled=True)
    weights = [trainer._mtp_weight(step, warmup, steps, mtp) for step in range(steps)]
    assert weights == pytest.approx(expected)


def test_run_training_rejects_device_and_data_contract_errors(tmp_path, monkeypatch):
    config = RunConfig(
        raw_data_dir=tmp_path,
        output_dir=tmp_path,
        job_tag="black_mage",
        model_variant="artzip",
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is required"):
        trainer.run_training(config, raw_paths=[tmp_path / "one.json"], validation_paths=[tmp_path / "val.json"], device_name="cuda")

    dataset = make_training_dataset(job_tag="machinist")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        trainer,
        "build_dataloaders",
        lambda *_args, **_kwargs: ([0], [0], dataset, dataset),
    )
    with pytest.raises(ValueError, match="config job_tag 'black_mage' != cache job_tag 'machinist'"):
        trainer.run_training(
            config,
            raw_paths=[tmp_path / "one.json"],
            validation_paths=[tmp_path / "val.json"],
            device_name="cpu",
        )

    unknown_dataset = make_training_dataset(job_tag="unknown")
    monkeypatch.setattr(
        trainer,
        "build_dataloaders",
        lambda *_args, **_kwargs: ([0], [0], unknown_dataset, unknown_dataset),
    )
    monkeypatch.setattr(trainer, "resolve_registered_job_tags", lambda: ("black_mage",))
    with pytest.raises(ValueError, match="has no registered combat state-machine route"):
        trainer.run_training(
            replace(config, job_tag=None),
            raw_paths=[tmp_path / "one.json"],
            validation_paths=[tmp_path / "val.json"],
            device_name="cpu",
        )


@pytest.mark.parametrize("model_variant", [None, "  "])
def test_run_training_rejects_missing_model_variant_before_loading_data(
    tmp_path,
    model_variant,
):
    config = RunConfig(
        raw_data_dir=tmp_path,
        output_dir=tmp_path,
        job_tag="black_mage",
        model_variant=model_variant,
    )

    with pytest.raises(
        ValueError,
        match="training model_variant must be configured before initialization",
    ):
        trainer.run_training(
            config,
            raw_paths=[tmp_path / "prepared.json"],
            validation_paths=[tmp_path / "val.json"],
            device_name="cpu",
        )


@pytest.mark.parametrize("saved_scheduler_step", (None, 7))
@pytest.mark.parametrize(("precision", "fp32_gradients"), [
    ("float32", False), ("bf16", False), ("bf16", True),
    ("float16", False), ("float16", True),
])
def test_run_training_orchestrates_checkpoint_saving(
    tmp_path, monkeypatch, caplog, saved_scheduler_step, precision, fp32_gradients,
):
    caplog.set_level(logging.INFO)
    dataset = make_training_dataset()

    calls: dict[str, object] = {"validation_count": 0, "checkpoints": [], "train_step_offsets": []}

    class ScalarRecorder:
        log_dir = str(tmp_path / "tensorboard" / "fake-run")

        def __init__(self):
            self.values = []
            self.closed = False

        def add_scalar(self, tag, value, step):
            self.values.append((tag, value, step))

        def close(self):
            self.closed = True

    tensorboard_writer = ScalarRecorder()
    tensorboard_output_dirs: list[Path] = []

    dataset.skill_vocab = SkillVocab.from_entries([(1001, 1), (1002, 2), (1003, 3)])

    class FakeModel(TinyModel):
        def __init__(self, data_spec, model_config, *, vocab_size, repetition):
            super().__init__()
            self.input_encoder = nn.Linear(1, 1, bias=False)
            self.encoder = nn.Sequential(nn.Linear(1, 1, bias=False))
            self.output_head = nn.Linear(1, 1, bias=False)
            calls["model_args"] = (data_spec, model_config, vocab_size, repetition)

    def fake_build_dataloaders(*args, **kwargs):
        calls["dataloader_args"] = (args, kwargs)
        return ([0], [0], dataset, dataset)

    def fake_train_epoch(*args, **kwargs):
        assert kwargs["tensorboard_monitor"] is not None
        expected_dtype = torch.float32 if fp32_gradients else model_dtype(precision)
        assert all(parameter.dtype == (
            expected_dtype if name.startswith(('encoder.', 'output_head.')) else torch.float32
        ) for name, parameter in args[0].named_parameters())
        assert ("master_weights" in args[2].state_dict()) == (expected_dtype != torch.float32)
        assert all(group["weight_decay"] == config.weight_decay for group in args[2].param_groups)
        if "resume_optimizer" in calls:
            assert all(group["lr"] == 0.02 for group in args[2].param_groups)
            scheduler = args[3]
            assert scheduler.lr_lambdas[0](scheduler.last_epoch + len(args[1])) == pytest.approx(0.0)
            for saved_state, current_state in zip(
                calls["resume_optimizer"].state.values(), args[2].state.values(), strict=True,
            ):
                assert current_state.keys() == saved_state.keys()
                for name, value in saved_state.items():
                    torch.testing.assert_close(current_state[name], value, rtol=0, atol=0)
        calls["train_step_offsets"].append(kwargs["global_step_offset"])
        return {
            "loss": 1.0,
            "cross_entropy_loss": 1.0,
            "value_preference_loss": 0.0,
            "top1_accuracy": 0.7,
            "top3_accuracy": 0.9,
        }

    def fake_validate(*args, **kwargs):
        calls["validation_count"] += 1
        top1 = 0.8 if calls["validation_count"] == 1 else 0.6
        return {
            "loss": 1.0,
            "cross_entropy_loss": 1.0,
            "value_preference_loss": 0.0,
            "top1_accuracy": top1,
            "top3_accuracy": 0.9,
        }

    def fake_pps(**kwargs):
        del kwargs
        pps = 280.0 if calls["validation_count"] == 1 else 360.0
        return {
            "val_pps": pps,
            "val_pps_normalized": pps / 400.0,
            "none_pps": pps - 40.0,
            "none_pps_normalized": (pps - 40.0) / 400.0,
        }

    def fake_save_checkpoint(
        path,
        _model,
        _optimizer,
        epoch,
        _config,
        _spec,
        metrics,
        *,
        input_contract,
        scheduler=None,
        best_key=None,
        best_val_metrics=None,
    ):
        assert input_contract.job_tag == "black_mage"
        assert scheduler is not None
        assert best_key is not None
        assert best_val_metrics is not None
        calls["checkpoints"].append((Path(path), epoch, metrics["top1_accuracy"]))

    monkeypatch.setattr(trainer, "build_dataloaders", fake_build_dataloaders)
    monkeypatch.setattr(trainer, "resolve_policy_cache_dir", lambda job: tmp_path / "cache")
    monkeypatch.setattr(trainer, "resolve_registered_job_tags", lambda: ("black_mage",))
    monkeypatch.setattr(trainer, "CausalPolicyModel", FakeModel)
    monkeypatch.setattr(trainer, "train_epoch", fake_train_epoch)
    monkeypatch.setattr(trainer, "validate", fake_validate)
    monkeypatch.setattr(trainer, "_save_checkpoint", fake_save_checkpoint)
    monkeypatch.setattr(
        trainer,
        "create_tensorboard_writer",
        lambda _config, output_dir, **_kwargs: (
            tensorboard_output_dirs.append(Path(output_dir)) or tensorboard_writer
        ),
    )

    config = RunConfig(
        raw_data_dir=tmp_path / "configured-data",
        output_dir=tmp_path / "configured-output",
        job_tag="black_mage",
        model_variant="artzip",
        max_epochs=2,
        warmup_steps=0,
        precision=precision,
        fp32_gradients=fp32_gradients,
        tensorboard=TensorBoardConfig(enabled=True, log_every_steps=1),
        model=ModelConfig(d_model=8, n_layers=1, n_heads=2, ff_dim=16),
    )
    monkeypatch.setattr("ccg_models_replay.pps.evaluate_training_metrics", fake_pps)
    result = trainer.run_training(
        config,
        raw_paths=[Path("sample.json")],
        validation_paths=[Path("val.json")],
        output_dir=tmp_path / "override-output",
        max_epochs=2,
        batch_size=4,
        learning_rate=0.01,
        device_name="cpu",
    )

    assert result["best_val_top1_accuracy"] == pytest.approx(0.8)
    assert result["best_val_pps"] == pytest.approx(280.0)
    assert result["best_val_score"] == pytest.approx(0.75)
    assert result["last_val_metrics"]["top1_accuracy"] == pytest.approx(0.6)
    assert result["last_val_metrics"]["val_pps"] == pytest.approx(360.0)
    assert result["output_dir"] == tmp_path / "override-output"
    assert calls["train_step_offsets"] == [0, 1]
    assert tensorboard_output_dirs == [config.output_dir]
    assert tensorboard_writer.closed
    assert any(
        tag == "验证/真实副本每秒平均威力（val_pps）" and step == 1
        for tag, _value, step in tensorboard_writer.values
    )
    assert calls["model_args"][2] == dataset.skill_vocab.size()
    model_log = next(
        record.getMessage() for record in caplog.records
        if "模型: job=black_mage model_variant=artzip" in record.getMessage()
    )
    expected_parameter_dtype = torch.float32 if fp32_gradients else model_dtype(precision)
    assert f"precision={precision}" in model_log
    assert "input_encoder_parameter_dtype=torch.float32" in model_log
    assert f"encoder_parameter_dtype={expected_parameter_dtype}" in model_log
    assert f"output_head_parameter_dtype={expected_parameter_dtype}" in model_log
    assert [entry[0].name for entry in calls["checkpoints"]] == [
        "epoch_001_val_pps_280.00.pt",
        "best.pt",
        "epoch_002_val_pps_360.00.pt",
        "final.pt",
    ]
    assert calls["checkpoints"][0][1] == 1
    assert calls["checkpoints"][1][1] == 1
    assert calls["checkpoints"][2][1] == 2
    assert calls["checkpoints"][3][1] == 2

    resume_model = FakeModel(
        DataSpec.from_dataset(dataset),
        config.model,
        vocab_size=4,
        repetition=config.repetition,
    )
    resume_dtype = torch.float32 if fp32_gradients else model_dtype(precision)
    set_parameter_dtype(resume_model, resume_dtype)
    resume_optimizer = trainer.build_optimizer(
        resume_model, config.optimizer, learning_rate=0.02, weight_decay=config.weight_decay,
    )
    for parameter in resume_model.parameters():
        parameter.grad = torch.full_like(parameter, 0.1)
    resume_optimizer.step()
    resume_scheduler = torch.optim.lr_scheduler.LambdaLR(resume_optimizer, lambda _: 1.0)
    resume_scheduler_state = resume_scheduler.state_dict()
    # 保存的历史 batch 数与当前 loader 长度不同，用于验证续训不会倒退日志步号。
    resume_scheduler_state["last_epoch"] = saved_scheduler_step
    resume_scheduler_state["_step_count"] = (saved_scheduler_step or 0) + 1
    resume_input_contract = ModelInputContract.from_training(
        skill_vocab=dataset.skill_vocab,
        data_spec=DataSpec.from_dataset(dataset),
        schema=dataset.schema,
        normalizer=dataset.normalizer,
    )
    resume_checkpoint = tmp_path / "epoch_001_val_pps_240.00.pt"
    resume_payload = {
        "epoch": 1,
        "model_state_dict": resume_model.state_dict(),
        "optimizer_state_dict": resume_optimizer.state_dict(),
        **({"scheduler_state_dict": resume_scheduler_state} if saved_scheduler_step is not None else {}),
        "model_config": asdict(config.model),
        "data_spec": asdict(DataSpec.from_dataset(dataset)),
        "model_variant": "artzip",
        "input_contract": resume_input_contract.to_dict(),
        "training_supervision": "dense",
        "training_precision": config.precision,
        "run_config": {
            "max_files": None, "validation_files": config.validation_files,
            "fp32_gradients": fp32_gradients,
        },
        "metrics": {
            "loss": 1.0,
            "cross_entropy_loss": 1.0,
            "value_preference_loss": 0.0,
            "top1_accuracy": 0.8,
            "top3_accuracy": 0.9,
            "val_pps": 280.0,
            "val_pps_normalized": 0.7,
            "none_pps": 240.0,
            "none_pps_normalized": 0.6,
            "top1_val_pps_average": 0.75,
        },
    }
    write_pt(resume_checkpoint, resume_payload)
    calls["checkpoints"] = []
    calls["train_step_offsets"] = []
    calls["resume_optimizer"] = resume_optimizer
    config = replace(config, weight_decay=0.5)
    resumed = trainer.run_training(
        config,
        raw_paths=[Path("sample.json")],
        validation_paths=[Path("val.json")],
        output_dir=tmp_path / "override-output",
        max_epochs=2,
        batch_size=4,
        learning_rate=0.01,
        device_name="cpu",
        resume_path=resume_checkpoint,
    )

    assert resumed["best_val_top1_accuracy"] == pytest.approx(0.8)
    assert resumed["best_val_pps"] == pytest.approx(280.0)
    assert resumed["last_val_metrics"]["top1_accuracy"] == pytest.approx(0.6)
    assert calls["train_step_offsets"] == [saved_scheduler_step if saved_scheduler_step is not None else 1]
    assert [entry[0].name for entry in calls["checkpoints"]] == [
        "epoch_002_val_pps_360.00.pt",
        "final.pt",
    ]

    forced_checkpoint = tmp_path / "epoch_001_val_pps_200.00.pt"
    forced_payload = {
        **resume_payload,
        "run_config": {"max_files": 1280, "fp32_gradients": fp32_gradients},
        "best_key": (999.0, 999.0, 999.0, 0.0),
        "best_val_metrics": {
            **resume_payload["metrics"],
            "top1_accuracy": 0.99,
            "top3_accuracy": 0.99,
            "val_pps": 3999.6,
            "val_pps_normalized": 9.999,
            "top1_val_pps_average": 5.494,
        },
    }
    write_pt(forced_checkpoint, forced_payload)
    calls["checkpoints"] = []
    calls["train_step_offsets"] = []
    forced = trainer.run_training(
        config,
        raw_paths=[Path("sample.json")],
        validation_paths=[Path("val.json")],
        output_dir=tmp_path / "override-output",
        max_epochs=2,
        batch_size=4,
        learning_rate=0.01,
        device_name="cpu",
        resume_path=forced_checkpoint,
        force_resume_data_mismatch=True,
    )

    assert forced["best_val_pps"] == pytest.approx(360.0)
    assert calls["train_step_offsets"] == [saved_scheduler_step if saved_scheduler_step is not None else 1]
    assert [entry[0].name for entry in calls["checkpoints"]] == [
        "epoch_002_val_pps_360.00.pt",
        "best.pt",
        "final.pt",
    ]


@pytest.mark.parametrize("failure_stage", ("pps", "hparams"))
def test_run_training_closes_tensorboard_writer_when_monitoring_or_validation_raises(
    tmp_path,
    monkeypatch,
    failure_stage,
):
    dataset = make_training_dataset()

    class FakeWriter:
        log_dir = str(tmp_path / "artifacts" / "tensorboard" / "failed-run")

        def __init__(self):
            self.closed = False
            self.hparams = []

        def add_scalar(self, *_args):
            pass

        def add_hparams(self, config, metrics, **kwargs):
            self.hparams.append((config, metrics, kwargs))
            if failure_stage == "hparams":
                raise RuntimeError("hparams failed")

        def close(self):
            self.closed = True

    dataset.skill_vocab = SkillVocab.from_entries([(1001, 1), (1002, 2)])

    class FakeModel(TinyModel):
        def __init__(self, *_args, **_kwargs):
            super().__init__()
            self.input_encoder = nn.Linear(1, 1, bias=False)
            self.encoder = nn.Sequential(nn.Linear(1, 1, bias=False))
            self.output_head = nn.Linear(1, 1, bias=False)

    writer = FakeWriter()
    monkeypatch.setattr(
        trainer,
        "create_tensorboard_writer",
        lambda *_args, **_kwargs: writer,
    )

    def fail_pps(**_kwargs):
        if failure_stage == "pps":
            raise RuntimeError("PPS evaluation failed")
        return {"val_pps": 1.0, "val_pps_normalized": 0.1,
                "none_pps": 1.0, "none_pps_normalized": 0.1}

    monkeypatch.setattr("ccg_models_replay.pps.evaluate_training_metrics", fail_pps)
    config = RunConfig(
        raw_data_dir=tmp_path / "raw",
        output_dir=tmp_path / "output",
        job_tag="black_mage",
        model_variant="artzip",
        max_epochs=1,
        tensorboard=TensorBoardConfig(enabled=True),
        model=ModelConfig(
            d_model=8,
            n_layers=1,
            n_heads=2,
            ff_dim=16,
        ),
    )
    metrics = {
        "loss": 1.0,
        "cross_entropy_loss": 1.0,
        "value_preference_loss": 0.0,
        "top1_accuracy": 0.7,
        "top3_accuracy": 0.9,
    }

    monkeypatch.setattr(
        trainer, "build_dataloaders",
        lambda *_args, **_kwargs: ([0], [0], dataset, dataset),
    )
    monkeypatch.setattr(trainer, "train_epoch", lambda *_args, **_kwargs: metrics)
    monkeypatch.setattr(trainer, "validate", lambda *_args, **_kwargs: metrics)
    monkeypatch.setattr(trainer, "resolve_policy_cache_dir", lambda _job: tmp_path / "cache")
    monkeypatch.setattr(trainer, "resolve_registered_job_tags", lambda: ("black_mage",))
    monkeypatch.setattr(trainer, "CausalPolicyModel", FakeModel)
    monkeypatch.setattr(trainer, "_save_checkpoint", lambda *_args, **_kwargs: None)

    expected_error = "PPS evaluation failed" if failure_stage == "pps" else "hparams failed"
    with pytest.raises(RuntimeError, match=expected_error):
        trainer.run_training(
            config,
            raw_paths=[tmp_path / "scene.json"],
            validation_paths=[tmp_path / "val.json"],
            device_name="cpu",
        )

    assert writer.closed
    assert len(writer.hparams) == 1
    assert writer.hparams[0][1]["验证/总损失"] == pytest.approx(1.0)
    assert writer.hparams[0][1]["训练/每轮/总损失"] == pytest.approx(1.0)
    assert writer.hparams[0][2]["global_step"] == 1


def test_run_training_rejects_empty_prepared_paths(tmp_path):
    config = RunConfig(raw_data_dir=tmp_path, output_dir=tmp_path, job_tag=None)

    with pytest.raises(FileNotFoundError, match="no prepared raw JSON"):
        trainer.run_training(config, raw_paths=[], validation_paths=[tmp_path / "val.json"], device_name="cpu")
