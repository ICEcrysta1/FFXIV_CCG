"""BC 训练编排：初始化、逐轮调用、监控和 checkpoint 生命周期。"""

from __future__ import annotations

import logging
import math
import random
from dataclasses import asdict, replace
from pathlib import Path

from ccg_contracts.data_spec import DataSpec
from ccg_contracts.game import resolve_registered_job_tags
from ccg_contracts.policy import resolve_policy_cache_dir
from ccg_contracts.training import MTPConfig, RunConfig
from ccg_data.encoding.context_encoding import ContextEncoder
from ccg_data.sampler import ShardBatchSampler
from ccg_kernels.cuda_graph.warmup import warmup_compiled_training
from ccg_kernels.mtp.prediction import MultiTokenPrediction
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.precision import load_tensor_dtypes, model_dtype
from ccg_models.input_contract import ModelInputContract
from ccg_models.model import CausalPolicyModel
from ccg_models.precision import set_parameter_dtype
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
    _best_metric_key,
    _epoch_checkpoint_name,
    _load_resume_checkpoint,
    _restore_best_state,
    _restore_rng_state,
    _restore_scheduler_state,
    _save_checkpoint,
    _top1_val_pps_average,
    _validate_resume_checkpoint,
)
from .dataloaders import build_dataloaders
from .epochs import train_epoch, validate
from .progress import format_metrics

logger = logging.getLogger(__name__)


def run_training(
    config: RunConfig,
    *,
    raw_paths: list[Path],
    validation_paths: list[Path],
    output_dir: Path | None = None,
    max_epochs: int | None = None,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    device_name: str = "cuda",
    resume_path: Path | None = None,
    force_resume_data_mismatch: bool = False,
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
    if not validation_paths:
        raise FileNotFoundError("no prepared VAL compiled caches supplied for validation")

    precision = load_tensor_dtypes()
    train_loader, val_loader, train_dataset, val_dataset = build_dataloaders(
        raw_paths,
        config,
        validation_paths=validation_paths,
        int_dtype=precision.int_dtype,
        float_dtype=precision.float_dtype,
        cache_dir=(resolve_policy_cache_dir(config.job_tag) if config.job_tag else None),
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
    resume_data_mismatch = False
    if resume_checkpoint is not None:
        resume_epoch, resume_data_mismatch = _validate_resume_checkpoint(
            resume_checkpoint,
            data_spec=data_spec,
            dataset=train_dataset,
            config=config,
            input_contract=input_contract,
            force_resume_data_mismatch=force_resume_data_mismatch,
        )
        if resume_epoch >= config.max_epochs:
            raise ValueError(
                f"resume checkpoint already reached epoch {resume_epoch}; "
                f"configured max_epochs is only {config.max_epochs}"
            )
    context_encoder = ContextEncoder(normalizer, input_contract.schema, layout=input_contract.schema.state_layout(data_spec.action_keys)).to(device=device)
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
    logger.info(
        "BC 优化器: %s learning_rate=%g weight_decay=%g",
        config.optimizer.name,
        config.learning_rate,
        config.weight_decay,
    )
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * (config.max_epochs - resume_epoch)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: _lr_lambda(step, config.warmup_steps, total_steps),
    )

    config.output_dir.mkdir(parents=True, exist_ok=True)
    tensorboard_writer = create_tensorboard_writer(
        config.tensorboard,
        tensorboard_output_dir,
        run_name="bc",
        model_variant=config.model_variant,
    )
    tensorboard_monitor = None
    global_step = 0
    last_train_metrics: dict[str, float] = {}
    last_val_metrics: dict[str, float] = {}
    try:
        if tensorboard_writer is not None:
            logger.info("TensorBoard events: %s", tensorboard_writer.log_dir)
        best_key: tuple[float, float, float, float] | None = None
        best_val_metrics: dict[str, float] = {}
        start_epoch = 1
        if resume_checkpoint is not None:
            optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
            for group in optimizer.param_groups:
                group["weight_decay"] = config.weight_decay
            _restore_scheduler_state(
                scheduler,
                resume_checkpoint,
                completed_steps=resume_epoch * steps_per_epoch,
            )
            start_epoch = resume_epoch + 1
            sampler = getattr(train_loader, "batch_sampler", None)
            if isinstance(sampler, ShardBatchSampler):
                sampler.set_epoch(resume_epoch)
            if resume_data_mismatch:
                logger.info(
                    "当前以强制数据上限不匹配模式续训，清空旧 checkpoint 的 best 基线，"
                    "改用当前训练/验证数据重新评估。"
                )
            else:
                best_key, best_val_metrics = _restore_best_state(
                    resume_checkpoint,
                    Path(resume_path),
                    pps_enabled=config.pps.enabled,
                )
            _restore_rng_state(resume_checkpoint)
            logger.info(
                "从 checkpoint=%s 的第 %d 轮继续训练，下一轮为 %d",
                resume_path,
                resume_epoch,
                start_epoch,
            )

        if device.type == "cuda":
            model._training_graph = warmup_compiled_training(model.encoder, config)

        # 窗口数可能变化，学习率和 MTP 都按已完成的真实步数加剩余批次计算终点。
        global_step = max(0, int(scheduler.last_epoch))
        total_steps += global_step
        tensorboard_monitor = (
            TensorBoardMonitor(
                tensorboard_writer,
                config.tensorboard,
                model=model,
                vocab=vocab,
                initial_step=global_step,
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
        for epoch in range(start_epoch, config.max_epochs + 1):
            train_epoch_kwargs = {
                "value_preference": config.value_preference,
                "runtime_debug": debug_recorder,
                "epoch": epoch,
                "max_epochs": config.max_epochs,
                "context_encoder": context_encoder,
            }
            if config.mtp.enabled:
                train_epoch_kwargs["mtp_schedule"] = lambda step: _mtp_weight(
                    step, config.warmup_steps, total_steps, config.mtp,
                )
            if tensorboard_writer is not None:
                train_epoch_kwargs.update(
                    tensorboard_writer=tensorboard_writer,
                    tensorboard_monitor=tensorboard_monitor,
                    tensorboard_log_every_steps=config.tensorboard.log_every_steps,
                    global_step_offset=global_step,
                )
            train_metrics = train_epoch(
                model,
                train_loader,
                optimizer,
                scheduler,
                device,
                config.precision,
                **train_epoch_kwargs,
            )
            global_step += steps_per_epoch
            last_train_metrics = train_metrics
            validation_kwargs = {
                "value_preference": config.value_preference,
                "epoch": epoch,
                "max_epochs": config.max_epochs,
                "context_encoder": context_encoder,
            }
            if tensorboard_monitor is not None:
                validation_kwargs.update(
                    tensorboard_monitor=tensorboard_monitor,
                    global_step=global_step,
                )
            val_metrics = validate(
                model,
                val_loader,
                device,
                config.precision,
                **validation_kwargs,
            )
            last_val_metrics = val_metrics
            if config.pps.enabled:
                from ccg_models_replay.pps import evaluate_training_metrics

                val_metrics.update(evaluate_training_metrics(
                    model=model, dataset=val_dataset, data_spec=data_spec,
                    vocab=vocab, config=config, device=device,
                ))
                val_metrics["top1_val_pps_average"] = _top1_val_pps_average(
                    val_metrics["top1_accuracy"],
                    val_metrics["val_pps_normalized"],
                )
            if tensorboard_writer is not None:
                epoch_step = global_step
                write_scalar_metrics(
                    tensorboard_writer,
                    train_metrics,
                    prefix="train/epoch",
                    global_step=epoch_step,
                )
                write_scalar_metrics(
                    tensorboard_writer,
                    val_metrics,
                    prefix="validation",
                    global_step=epoch_step,
                )
                write_scalar_metrics(
                    tensorboard_writer, {"index": epoch}, prefix="epoch", global_step=epoch_step,
                )
                tensorboard_monitor.log_epoch(global_step=epoch_step)
            if config.pps.enabled:
                logger.info(
                    "\n%s",
                    format_metrics(val_metrics, epoch=f"{epoch}/{config.max_epochs}"),
                )

            current_key = _best_metric_key(val_metrics, pps_enabled=config.pps.enabled)
            is_best = best_key is None or current_key > best_key
            if is_best:
                best_key = current_key
                best_val_metrics = dict(val_metrics)

            checkpoint_names = [_epoch_checkpoint_name(epoch, val_metrics)]
            if is_best:
                checkpoint_names.append("best.pt")
            for checkpoint_name in checkpoint_names:
                _save_checkpoint(
                    config.output_dir / checkpoint_name,
                    model,
                    optimizer,
                    epoch,
                    config,
                    data_spec,
                    val_metrics,
                    input_contract=input_contract,
                    scheduler=scheduler,
                    best_key=best_key,
                    best_val_metrics=best_val_metrics,
                )

        _save_checkpoint(
            config.output_dir / "final.pt",
            model,
            optimizer,
            config.max_epochs,
            config,
            data_spec,
            last_val_metrics,
            input_contract=input_contract,
            scheduler=scheduler,
            best_key=best_key,
            best_val_metrics=best_val_metrics,
        )
        return {
            "data_spec": data_spec,
            "best_val_score": None if best_key is None else best_key[0],
            "best_val_top1_accuracy": best_val_metrics.get("top1_accuracy", 0.0),
            "best_val_pps": best_val_metrics.get("val_pps", 0.0),
            "last_val_metrics": last_val_metrics,
            "output_dir": config.output_dir,
        }
    finally:
        try:
            if tensorboard_monitor is not None:
                tensorboard_monitor.finish(
                    {
                        **{f"train/epoch/{key}": value for key, value in last_train_metrics.items()},
                        **{f"validation/{key}": value for key, value in last_val_metrics.items()},
                    },
                    global_step=max(global_step, int(scheduler.last_epoch)),
                )
        finally:
            close_tensorboard_writer(tensorboard_writer)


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
