"""BC 训练编排：初始化、逐轮调用、监控和 checkpoint 生命周期。"""

from __future__ import annotations

import logging
import math
import random
from collections.abc import Callable, Mapping
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

from ccg_benchmark.evaluation import (
    BenchmarkResult,
    benchmark_fingerprint,
    evaluate,
    resolve_benchmark_batch_size,
)
from ccg_benchmark.suite import load_suite
from ccg_contracts.data_spec import DataSpec
from ccg_contracts.game import resolve_registered_job_tags
from ccg_contracts.training import MTPConfig, RunConfig
from ccg_data.encoding.context_encoding import ContextEncoder
from ccg_data.sampler import WindowBatchSampler
from ccg_kernels.cuda_graph.warmup import warmup_compiled_training
from ccg_kernels.mtp.prediction import MultiTokenPrediction
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.precision import load_tensor_dtypes, model_dtype
from ccg_models.input_contract import ModelInputContract
from ccg_models.model import CausalPolicyModel
from ccg_models.precision import set_parameter_dtype
from ccg_models_inference.policy import PolicyInference
from ccg_tensorboard.monitor import TensorBoardMonitor
from ccg_tensorboard.writer import (
    close_tensorboard_writer,
    create_tensorboard_writer,
    write_scalar_metrics,
)

from ..diagnostics import RuntimeDebugRecorder
from ..optimizer import build_optimizer
from .checkpoint import (
    _TRAINING_SUPERVISION,
    _load_resume_checkpoint,
    _restore_best_benchmark,
    _restore_rng_state,
    _save_checkpoint,
    _validate_resume_checkpoint,
)
from .dataloaders import build_dataloader
from .epochs import train_epoch
from .progress import BenchmarkProgress

logger = logging.getLogger(__name__)


def run_training(
    config: RunConfig,
    *,
    raw_paths: list[Path],
    output_dir: Path | None = None,
    max_epochs: int | None = None,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    device_name: str = "cuda",
    resume_path: Path | None = None,
) -> dict[str, object]:
    """执行完整 BC 训练并保存逐轮、best/final checkpoint。"""
    tensorboard_output_dir = config.output_dir
    if output_dir is not None:
        config = replace(config, output_dir=Path(output_dir))
    if max_epochs is not None:
        config = replace(config, max_epochs=max_epochs)
    if batch_size is not None:
        config = replace(config, batch_size=batch_size)
    if learning_rate is not None:
        config = replace(config, learning_rate=learning_rate)
    if config.max_epochs < 1:
        raise ValueError("training.max_epochs must be >= 1")

    resume_checkpoint = _load_resume_checkpoint(resume_path) if resume_path is not None else None

    _seed_everything(config.seed)
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by TRAINING_DEVICE=cuda, but torch.cuda.is_available() is false")
    device = torch.device(device_name)
    if not raw_paths:
        raise FileNotFoundError("no prepared raw JSON files supplied for training")
    model_variant = config.model_variant
    if not isinstance(model_variant, str) or not model_variant.strip():
        raise ValueError("training model_variant must be configured before initialization")
    if model_variant != model_variant.strip():
        config = replace(config, model_variant=model_variant.strip())
    precision = load_tensor_dtypes()
    train_loader, train_dataset = build_dataloader(
        raw_paths,
        config,
        int_dtype=precision.int_dtype,
        float_dtype=precision.float_dtype,
    )
    data_spec = DataSpec.from_dataset(train_dataset)
    if config.job_tag is not None and config.job_tag != data_spec.job_tag:
        raise ValueError(f"config job_tag {config.job_tag!r} != cache job_tag {data_spec.job_tag!r}")
    if data_spec.job_tag not in resolve_registered_job_tags():
        raise ValueError(
            f"cache job_tag {data_spec.job_tag!r} has no registered combat state-machine route"
        )
    normalizer = train_dataset.normalizer
    if normalizer is None:
        raise ValueError("training dataset must expose its normalizer")
    input_contract = ModelInputContract.from_training(
        data_spec=data_spec,
        schema=train_dataset.schema,
        normalizer=normalizer,
        skill_vocab=train_dataset.skill_vocab,
    )
    resume_epoch = 0
    if resume_checkpoint is not None:
        resume_epoch = _validate_resume_checkpoint(
            resume_checkpoint,
            data_spec=data_spec,
            config=config,
            input_contract=input_contract,
        )
        if resume_epoch >= config.max_epochs:
            raise ValueError(
                f"resume checkpoint already reached epoch {resume_epoch}; "
                f"configured max_epochs is only {config.max_epochs}"
            )
    context_encoder = ContextEncoder(normalizer, input_contract.schema, layout=train_dataset.state_layout).to(device=device)
    vocab = train_dataset.skill_vocab
    model = CausalPolicyModel(
        data_spec,
        config.model,
        vocab_size=vocab.size(),
        repetition=config.repetition,
    ).to(device=device)
    # 输入投影与 HC 保留 FP32；主干与输出头沿用既有参数和梯度精度。
    parameter_dtype = model_dtype(config.parameter_precision)
    set_parameter_dtype(model, parameter_dtype)
    suite = load_suite()
    benchmark_batch_size = resolve_benchmark_batch_size()
    policy = PolicyInference.from_model(
        model, data_spec=data_spec, input_contract=input_contract, precision=config.precision,
    )
    suite_fingerprint = benchmark_fingerprint(
        suite, device=policy.input_device.type, precision=policy.precision, batch_size=benchmark_batch_size,
    )

    def score_benchmark(*, on_progress: Callable[[int, int], None] | None = None) -> BenchmarkResult:
        was_training = model.training
        model.eval()
        try:
            result = evaluate(policy, suite, batch_size=benchmark_batch_size, on_progress=on_progress)
        finally:
            model.train(was_training)
        if not math.isfinite(result.ppcd) or result.ppcd < 0:
            raise ValueError(f"invalid Benchmark PPCD: {result.ppcd}")
        return result

    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint["model_state_dict"])
    if config.mtp.enabled:
        model.mtp = MultiTokenPrediction(config.model, config.mtp.depth).to(
            device=device, dtype=parameter_dtype,
        )
        if resume_checkpoint is not None:
            model.mtp.load_state_dict(resume_checkpoint["mtp_state_dict"])
    if config.activation_checkpoint_ffn:
        model.enable_activation_checkpoint_ffn()
    if config.activation_checkpoint_attention:
        model.enable_activation_checkpoint_attention(
            block=config.activation_checkpoint_attention_block
        )
    runtime_debug = RuntimeDebugRecorder(
        device=device,
        config=config.runtime_debug,
        output_path=config.output_dir / config.runtime_debug.output_filename,
        context_capacity=config.model.context_capacity,
    )
    debug_recorder = runtime_debug if runtime_debug.enabled else None
    set_runtime_debug = getattr(model, "set_runtime_debug", None)
    if callable(set_runtime_debug):
        set_runtime_debug(debug_recorder)
    logger.info(
        "模型: job=%s model_variant=%s actions=%d state=%d scene=%d skill_features=%d layers=%d d_model=%d activation=%s ff_dim=%d precision=%s"
        " input_encoder_parameter_dtype=%s encoder_parameter_dtype=%s output_head_parameter_dtype=%s"
        " ffn_checkpoint=%s attention_checkpoint=%s device=%s",
        data_spec.job_tag,
        config.model_variant,
        data_spec.num_actions,
        data_spec.state_dim,
        data_spec.scene_dim,
        data_spec.skill_feature_dim,
        config.model.n_layers,
        config.model.d_model,
        config.model.transformer_activation,
        config.model.ff_dim,
        config.precision,
        next(model.input_encoder.parameters()).dtype,
        next(model.encoder.parameters()).dtype,
        next(model.output_head.parameters()).dtype,
        config.activation_checkpoint_ffn,
        config.activation_checkpoint_attention,
        device,
    )

    optimizer = build_optimizer(
        model,
        config.optimizer,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    steps_per_epoch = len(train_loader)
    global_step = 0
    if resume_checkpoint is not None:
        optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
        for group in optimizer.param_groups:
            group["weight_decay"] = config.weight_decay
            if learning_rate is None:
                group.setdefault("initial_lr", group["lr"])
            else:
                group["initial_lr"] = config.learning_rate
        schedule = resume_checkpoint.get("scheduler_state_dict") or {}
        global_step = int(schedule.get("last_epoch", resume_epoch * steps_per_epoch))

    # 延长训练或换数据后，续训首步就要用新终点计算学习率，旧计划可能已衰减到零。
    total_steps = global_step + steps_per_epoch * (config.max_epochs - resume_epoch)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: _lr_lambda(step, config.warmup_steps, total_steps),
        last_epoch=global_step - 1,
    )
    logger.info(
        "BC 优化器: %s learning_rate=%g weight_decay=%g",
        config.optimizer.name,
        scheduler.base_lrs[0],
        config.weight_decay,
    )

    config.output_dir.mkdir(parents=True, exist_ok=True)
    tensorboard_writer = create_tensorboard_writer(
        config.tensorboard,
        tensorboard_output_dir,
        model_variant=config.model_variant,
    )
    try:
        if tensorboard_writer is not None:
            logger.info("TensorBoard events: %s", tensorboard_writer.log_dir)
        best_benchmark_ppcd: float | None = None
        start_epoch = resume_epoch + 1
        if resume_checkpoint is not None:
            sampler = getattr(train_loader, "batch_sampler", None)
            if isinstance(sampler, WindowBatchSampler):
                sampler.set_epoch(resume_epoch)
            _restore_rng_state(resume_checkpoint)

            def score_previous_best(checkpoint: Mapping[str, object]) -> float:
                # 策略权重已在续训校验中与当前模型对齐，MTP 权重单独保存。
                strict = not config.mtp.enabled
                try:
                    model.load_state_dict(checkpoint["model_state_dict"], strict=strict)
                    return score_benchmark().ppcd
                finally:
                    model.load_state_dict(resume_checkpoint["model_state_dict"], strict=strict)

            best_benchmark_ppcd = _restore_best_benchmark(
                resume_checkpoint, resume_path, config.output_dir / "best.pt",
                suite_fingerprint=suite_fingerprint,
                evaluate_resume=lambda: score_benchmark().ppcd, evaluate_best=score_previous_best,
            )
            logger.info("续训 Benchmark 综合 PPCD 基线 %.2f", best_benchmark_ppcd)
            logger.info(
                "从 checkpoint=%s 的第 %d 轮继续训练，下一轮为 %d",
                resume_path,
                resume_epoch,
                start_epoch,
            )

        if device.type == "cuda":
            model._training_graph = warmup_compiled_training(model.encoder, config)

        tensorboard_monitor = (
            TensorBoardMonitor(
                tensorboard_writer,
                config.tensorboard,
                model=model,
                vocab=vocab,
                initial_step=global_step,
                benchmark_categories=tuple(category.id for category in suite.categories_for_job(data_spec.job_tag)),
                metadata={
                    "training": asdict(config),
                    "training_supervision": _TRAINING_SUPERVISION,
                    "resume_path": str(resume_path) if resume_path is not None else None,
                    "resume_epoch": resume_epoch,
                },
            )
            if tensorboard_writer is not None
            else None
        )
        mtp_schedule = (
            partial(_mtp_weight, warmup_steps=config.warmup_steps, total_steps=total_steps, mtp=config.mtp)
            if config.mtp.enabled else None
        )
        for epoch in range(start_epoch, config.max_epochs + 1):
            train_metrics = train_epoch(
                model,
                train_loader,
                optimizer,
                scheduler,
                device,
                config.precision,
                value_preference=config.value_preference,
                mtp_schedule=mtp_schedule,
                runtime_debug=debug_recorder,
                epoch=epoch,
                max_epochs=config.max_epochs,
                tensorboard_writer=tensorboard_writer,
                tensorboard_monitor=tensorboard_monitor,
                tensorboard_log_every_steps=config.tensorboard.log_every_steps,
                global_step_offset=global_step,
                context_encoder=context_encoder,
            )
            global_step = scheduler.last_epoch
            last_train_metrics = train_metrics
            with BenchmarkProgress(epoch=epoch, max_epochs=config.max_epochs) as progress:
                benchmark = score_benchmark(on_progress=progress.update)
                progress.finish(benchmark.ppcd)
            benchmark_ppcd = benchmark.ppcd
            improves_best = best_benchmark_ppcd is None or benchmark_ppcd > best_benchmark_ppcd
            if improves_best:
                best_benchmark_ppcd = benchmark_ppcd
            epoch_name = f"epoch_{epoch:03d}.pt"
            best_names = ("best.pt",) if improves_best else ()
            if epoch == config.max_epochs:
                # 末轮编号发布后不能继续优化，因此先保存 final 和更新后的 best。
                checkpoint_names = ("final.pt", *best_names, epoch_name)
            else:
                checkpoint_names = (epoch_name, *best_names)
            for checkpoint_name in checkpoint_names:
                _save_checkpoint(
                    config.output_dir / checkpoint_name,
                    model,
                    optimizer,
                    epoch,
                    config,
                    data_spec,
                    train_metrics,
                    input_contract=input_contract,
                    scheduler=scheduler,
                    benchmark_ppcd=benchmark_ppcd,
                    benchmark_suite_fingerprint=suite_fingerprint,
                )
            if tensorboard_monitor is not None:
                write_scalar_metrics(
                    tensorboard_writer, train_metrics, prefix="train/epoch", global_step=global_step,
                )
                write_scalar_metrics(
                    tensorboard_writer, {"index": epoch}, prefix="epoch", global_step=global_step,
                )
                tensorboard_monitor.log_benchmark(
                    ppcd=benchmark_ppcd,
                    best_ppcd=best_benchmark_ppcd,
                    category_ppcd={category.id: category.ppcd for category in benchmark.categories},
                    global_step=global_step,
                )
                tensorboard_monitor.log_epoch(global_step=global_step)

        if tensorboard_monitor is not None:
            tensorboard_monitor.finish(
                {f"train/epoch/{key}": value for key, value in last_train_metrics.items()}
                | {"benchmark/ppcd": benchmark_ppcd},
                global_step=global_step,
            )
    except BaseException as training_error:
        try:
            close_tensorboard_writer(tensorboard_writer)
        except Exception as close_error:  # noqa: BLE001 -- 清理异常不能替换训练失败。
            training_error.add_note(f"关闭 TensorBoard 事件写入器时出错：{close_error}")
        raise
    close_tensorboard_writer(tensorboard_writer)
    return {
        "data_spec": data_spec,
        "best_benchmark_ppcd": best_benchmark_ppcd,
        "last_train_metrics": last_train_metrics,
        "output_dir": config.output_dir,
    }


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def _lr_lambda(current_step: int, warmup_steps: int, total_steps: int) -> float:
    if current_step < warmup_steps:
        return float(current_step + 1) / float(max(1, warmup_steps))
    progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


def _mtp_weight(current_step: int, warmup_steps: int, total_steps: int, mtp: MTPConfig) -> float:
    """按本次更新前已完成的步数，复用 BC 的线性预热与余弦衰减。"""
    if current_step == 0:
        return 0.0 if warmup_steps else mtp.peak_weight
    if current_step >= total_steps - 1:
        return mtp.final_weight
    # 预热过长时为末次更新保留终值，预热仅一步时将峰值放到第二步。
    peak_step = min(max(1, warmup_steps - 1), total_steps - 2) if warmup_steps else 0
    if current_step < peak_step:
        return mtp.peak_weight * current_step / peak_step
    decay = _lr_lambda(current_step, peak_step, total_steps - 1)
    return mtp.final_weight + (mtp.peak_weight - mtp.final_weight) * decay
