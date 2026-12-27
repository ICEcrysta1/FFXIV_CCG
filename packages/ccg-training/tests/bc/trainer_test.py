from __future__ import annotations

import logging
import random
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from ccg_benchmark.suite import BenchmarkCategory, BenchmarkSuite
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


@pytest.fixture
def mock_benchmark_policy(monkeypatch):
    monkeypatch.setattr(
        trainer.PolicyInference, "from_model",
        lambda model, **_kwargs: SimpleNamespace(input_device=model.output_head.weight.device, precision="float32"),
    )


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
        trainer.run_training(config, raw_paths=[tmp_path / "one.json"], device_name="cuda")

    dataset = make_training_dataset(job_tag="machinist")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        trainer,
        "build_dataloader",
        lambda *_args, **_kwargs: ([0], dataset),
    )
    with pytest.raises(ValueError, match="config job_tag 'black_mage' != cache job_tag 'machinist'"):
        trainer.run_training(
            config,
            raw_paths=[tmp_path / "one.json"],
            device_name="cpu",
        )

    unknown_dataset = make_training_dataset(job_tag="unknown")
    monkeypatch.setattr(
        trainer,
        "build_dataloader",
        lambda *_args, **_kwargs: ([0], unknown_dataset),
    )
    monkeypatch.setattr(trainer, "resolve_registered_job_tags", lambda: ("black_mage",))
    with pytest.raises(ValueError, match="has no registered combat state-machine route"):
        trainer.run_training(
            replace(config, job_tag=None),
            raw_paths=[tmp_path / "one.json"],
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
            device_name="cpu",
        )


@pytest.mark.parametrize(("saved_scheduler_step", "resume_lr", "has_matching_best"), [
    (None, None, False), (7, None, False), (7, 0.01, True),
])
@pytest.mark.parametrize(("precision", "fp32_gradients"), [
    ("float32", False), ("bf16", False), ("bf16", True),
    ("float16", False), ("float16", True),
])
def test_run_training_orchestrates_checkpoint_saving(
    tmp_path, monkeypatch, caplog, capsys, mock_benchmark_policy,
    saved_scheduler_step, resume_lr, has_matching_best, precision, fp32_gradients,
):
    caplog.set_level(logging.INFO)
    dataset = make_training_dataset()

    calls: dict[str, object] = {"checkpoints": [], "train_step_offsets": []}

    class ScalarRecorder:
        log_dir = str(tmp_path / "tensorboard" / "fake-run")

        def __init__(self):
            self.values = []
            self.closed = False
            self.layout = None

        def add_scalar(self, tag, value, step):
            self.values.append((tag, value, step))

        def add_custom_scalars(self, layout):
            self.layout = layout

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
            calls["model"] = self

    def fake_build_dataloader(*args, **kwargs):
        calls["dataloader_args"] = (args, kwargs)
        return ([0], dataset)

    def fake_train_epoch(*args, **kwargs):
        assert args[0].training
        assert kwargs["tensorboard_monitor"] is not None
        expected_dtype = torch.float32 if fp32_gradients else model_dtype(precision)
        assert all(parameter.dtype == (
            expected_dtype if name.startswith(('encoder.', 'output_head.')) else torch.float32
        ) for name, parameter in args[0].named_parameters())
        assert ("master_weights" in args[2].state_dict()) == (expected_dtype != torch.float32)
        assert all(group["weight_decay"] == config.weight_decay for group in args[2].param_groups)
        optimizer, scheduler = args[2:4]
        if "resume_optimizer" in calls:
            step = scheduler.last_epoch
            base_lr = 0.02 if resume_lr is None else resume_lr
            expected_lr = base_lr * trainer._lr_lambda(step, 0, step + len(args[1]))
            assert expected_lr > 0
            assert all(group["lr"] == pytest.approx(expected_lr) for group in args[2].param_groups)
            assert scheduler.lr_lambdas[0](scheduler.last_epoch + len(args[1])) == pytest.approx(0.0)
            for saved_state, current_state in zip(
                calls["resume_optimizer"].state.values(), args[2].state.values(), strict=True,
            ):
                assert current_state.keys() == saved_state.keys()
                for name, value in saved_state.items():
                    torch.testing.assert_close(current_state[name], value, rtol=0, atol=0)
        calls["train_step_offsets"].append(kwargs["global_step_offset"])
        optimizer.step()
        scheduler.step()
        epoch = kwargs["epoch"]
        return {
            "loss": 1.0 + epoch,
            "cross_entropy_loss": 3.0 - epoch,
            "value_preference_loss": 0.0,
            "top1_accuracy": 0.8 if epoch == 1 else 0.6,
            "top3_accuracy": 0.9,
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
        benchmark_ppcd,
        benchmark_suite_fingerprint,
    ):
        assert input_contract.job_tag == "black_mage"
        assert scheduler is not None
        calls["suite_fingerprint"] = benchmark_suite_fingerprint
        calls["checkpoints"].append((Path(path), epoch, metrics["cross_entropy_loss"], benchmark_ppcd))
        if path.name == "best.pt":
            write_pt(path, {
                "train_metrics": metrics,
                "benchmark_ppcd": benchmark_ppcd,
                "benchmark_suite_fingerprint": benchmark_suite_fingerprint,
            })

    scores = iter((250.0, 200.0))
    suite = BenchmarkSuite(1, (
        BenchmarkCategory("dummy", "木桩", 10.0, ()),
        BenchmarkCategory("opening_recovery", "异常起手", 10.0, (), "black_mage"),
        BenchmarkCategory("burst", "爆发", 10.0, (), "machinist"),
    ))

    def fake_evaluate(_policy, requested_suite, *, on_progress, **_kwargs):
        assert not calls["model"].training
        assert requested_suite is suite
        if on_progress is not None:
            for completed in range(4):
                on_progress(completed, 3)
        score = next(scores)
        categories = tuple(
            SimpleNamespace(id=category.id, ppcd=score + 5.0 - index * 10.0)
            for index, category in enumerate(suite.categories_for_job("black_mage"))
        )
        return SimpleNamespace(ppcd=score, categories=categories)

    monkeypatch.setattr(trainer, "build_dataloader", fake_build_dataloader)
    monkeypatch.setattr(trainer, "resolve_registered_job_tags", lambda: ("black_mage",))
    monkeypatch.setattr(trainer, "CausalPolicyModel", FakeModel)
    monkeypatch.setattr(trainer, "train_epoch", fake_train_epoch)
    monkeypatch.setattr(trainer, "_save_checkpoint", fake_save_checkpoint)
    monkeypatch.setattr(trainer, "load_suite", lambda: suite)
    monkeypatch.setattr(trainer, "evaluate", fake_evaluate)
    monkeypatch.setattr(
        trainer,
        "create_tensorboard_writer",
        lambda _config, output_dir, *, model_variant: (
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
    result = trainer.run_training(
        config,
        raw_paths=[Path("sample.json")],
        output_dir=tmp_path / "override-output",
        max_epochs=2,
        batch_size=4,
        learning_rate=0.01,
        device_name="cpu",
    )

    assert result["best_benchmark_ppcd"] == pytest.approx(250.0)
    header_one, row_one, header_two, row_two = capsys.readouterr().err.splitlines()
    assert header_one.split() == header_two.split() == ["Val", "PPCD"]
    assert "1/2   250.00: 100%" in row_one and "3/3" in row_one
    assert "2/2   200.00: 100%" in row_two and "3/3" in row_two
    assert result["last_train_metrics"]["top1_accuracy"] == pytest.approx(0.6)
    assert result["output_dir"] == tmp_path / "override-output"
    assert calls["train_step_offsets"] == [0, 1]
    assert tensorboard_output_dirs == [config.output_dir]
    assert tensorboard_writer.closed
    assert any(
        tag == "训练/每轮/Top-1准确率" and step == 1
        for tag, _value, step in tensorboard_writer.values
    )
    assert ("benchmark/ppcd", 200.0, 2) in tensorboard_writer.values
    assert ("benchmark/best_ppcd", 250.0, 2) in tensorboard_writer.values
    assert ("benchmark/categories/dummy/ppcd", 205.0, 2) in tensorboard_writer.values
    assert ("benchmark/categories/opening_recovery/ppcd", 195.0, 2) in tensorboard_writer.values
    assert tensorboard_writer.layout["Benchmark"]["各类别 PPCD"][1] == [
        "benchmark/categories/dummy/ppcd", "benchmark/categories/opening_recovery/ppcd",
    ]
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
        "epoch_001.pt",
        "best.pt",
        "final.pt",
        "epoch_002.pt",
    ]
    assert calls["checkpoints"][1][1:] == (1, 2.0, 250.0)
    assert calls["checkpoints"][3][1:] == (2, 1.0, 200.0)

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
    for group in resume_optimizer.param_groups:
        group["lr"] = 0.0
    # 保存的历史 batch 数与当前 loader 长度不同，用于验证续训不会倒退日志步号。
    resume_scheduler_state["last_epoch"] = saved_scheduler_step
    resume_scheduler_state["_step_count"] = (saved_scheduler_step or 0) + 1
    resume_input_contract = ModelInputContract.from_training(
        skill_vocab=dataset.skill_vocab,
        data_spec=DataSpec.from_dataset(dataset),
        schema=dataset.schema,
        normalizer=dataset.normalizer,
    )
    resume_output = tmp_path / "resume-output"
    resume_directory = resume_output if has_matching_best else tmp_path
    resume_checkpoint = resume_directory / "epoch_001_val_pps_240.00.pt"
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
            "max_files": 1280, "validation_files": 101,
            "fp32_gradients": fp32_gradients,
        },
        "metrics": {"cross_entropy_loss": 0.1},
        "best_val_metrics": {"cross_entropy_loss": 0.1},
    }
    if saved_scheduler_step is not None:
        resume_payload["best_train_cross_entropy_loss"] = 0.8
    if has_matching_best:
        resume_payload.update(benchmark_suite_fingerprint=calls["suite_fingerprint"], benchmark_ppcd=250.0)
    write_pt(resume_checkpoint, resume_payload)
    if has_matching_best:
        write_pt(resume_output / "best.pt", {
            **resume_payload,
            "benchmark_ppcd": 270.0,
        })
    scores = iter((260.0,) if has_matching_best else (230.0, 260.0))
    calls["checkpoints"] = []
    calls["train_step_offsets"] = []
    calls["resume_optimizer"] = resume_optimizer
    config = replace(config, weight_decay=0.5)
    resumed = trainer.run_training(
        config,
        raw_paths=[Path("sample.json")],
        output_dir=resume_output,
        max_epochs=2,
        batch_size=4,
        learning_rate=resume_lr,
        device_name="cpu",
        resume_path=resume_checkpoint,
    )

    assert resumed["best_benchmark_ppcd"] == pytest.approx(270.0 if has_matching_best else 260.0)
    assert (resume_output / "best.pt").is_file()
    assert resumed["last_train_metrics"]["top1_accuracy"] == pytest.approx(0.6)
    assert calls["train_step_offsets"] == [saved_scheduler_step if saved_scheduler_step is not None else 1]
    assert (
        "benchmark/best_ppcd", 270.0 if has_matching_best else 260.0, calls["train_step_offsets"][0] + 1,
    ) in tensorboard_writer.values
    assert [entry[0].name for entry in calls["checkpoints"]] == [
        "final.pt",
        *([] if has_matching_best else ["best.pt"]),
        "epoch_002.pt",
    ]


@pytest.mark.parametrize(
    "failure_stage", ("training", "training_with_close", "benchmark", "epoch_summary", "final", "best", "hparams"),
)
def test_run_training_closes_tensorboard_writer_when_monitoring_or_training_raises(
    tmp_path,
    monkeypatch,
    mock_benchmark_policy,
    failure_stage,
):
    dataset = make_training_dataset()

    class FakeWriter:
        log_dir = str(tmp_path / "artifacts" / "tensorboard" / "failed-run")

        def __init__(self):
            self.closed = False
            self.hparams = []

        def add_scalar(self, tag, _value, step):
            if failure_stage == "epoch_summary" and tag.startswith("训练/每轮/") and step == 1:
                raise RuntimeError("epoch_summary failed")

        def add_hparams(self, config, metrics, **kwargs):
            self.hparams.append((config, metrics, kwargs))
            if failure_stage == "hparams":
                raise RuntimeError("hparams failed")

        def close(self):
            self.closed = True
            if failure_stage == "training_with_close":
                raise OSError("close failed")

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
        lambda _config, _output_dir, *, model_variant: writer,
    )

    config = RunConfig(
        raw_data_dir=tmp_path / "raw",
        output_dir=tmp_path / "output",
        job_tag="black_mage",
        model_variant="artzip",
        max_epochs=2,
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
        trainer, "build_dataloader",
        lambda *_args, **_kwargs: ([0], dataset),
    )
    def train_one_step(_model, _loader, optimizer, scheduler, *_args, epoch, **_kwargs):
        if failure_stage in ("training", "training_with_close") and epoch == 2:
            raise RuntimeError("training failed")
        optimizer.step()
        scheduler.step()
        return metrics | {"cross_entropy_loss": 1.0 / epoch}

    saved_names = []
    scores = iter((250.0, 260.0))

    def evaluate_epoch(_policy, _suite, **_kwargs):
        score = next(scores)
        if score == 260.0 and failure_stage == "benchmark":
            raise RuntimeError("benchmark failed")
        return SimpleNamespace(ppcd=score, categories=())

    def save_checkpoint(path, _model, _optimizer, epoch, *_args, **_kwargs):
        if epoch == 2 and path.name == f"{failure_stage}.pt":
            raise RuntimeError(f"{failure_stage} failed")
        saved_names.append(path.name)

    monkeypatch.setattr(trainer, "train_epoch", train_one_step)
    monkeypatch.setattr(trainer, "evaluate", evaluate_epoch)
    monkeypatch.setattr(trainer, "resolve_registered_job_tags", lambda: ("black_mage",))
    monkeypatch.setattr(trainer, "CausalPolicyModel", FakeModel)
    monkeypatch.setattr(trainer, "_save_checkpoint", save_checkpoint)

    expected_error = f"{failure_stage.removesuffix('_with_close')} failed"
    with pytest.raises(RuntimeError, match=expected_error) as error:
        trainer.run_training(
            config,
            raw_paths=[tmp_path / "scene.json"],
            device_name="cpu",
        )

    assert writer.closed
    if failure_stage == "training_with_close":
        assert "close failed" in error.value.__notes__[0]
    assert saved_names[:2] == ["epoch_001.pt", "best.pt"]
    if failure_stage == "hparams":
        assert saved_names[2:] == ["final.pt", "best.pt", "epoch_002.pt"]
        assert len(writer.hparams) == 1
        assert writer.hparams[0][1]["训练/每轮/总损失"] == pytest.approx(1.0)
        assert writer.hparams[0][2]["global_step"] == 2
    else:
        assert not writer.hparams
        assert saved_names[2:] == (["final.pt"] if failure_stage == "best" else [])


def test_run_training_rejects_empty_prepared_paths(tmp_path):
    config = RunConfig(raw_data_dir=tmp_path, output_dir=tmp_path, job_tag=None)

    with pytest.raises(FileNotFoundError, match="no prepared raw JSON"):
        trainer.run_training(config, raw_paths=[], device_name="cpu")
