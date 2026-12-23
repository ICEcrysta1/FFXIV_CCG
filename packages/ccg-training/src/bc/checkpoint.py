"""训练 checkpoint 的保存、续训校验和运行状态恢复。"""

from __future__ import annotations

import logging
import random
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

from ccg_contracts.data_spec import DataSpec
from ccg_contracts.policy import ModelConfig
from ccg_contracts.training import RunConfig
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.serialization import safe_torch_load, stringify_paths, write_pt
from ccg_models.checkpoint import (
    checkpoint_data_counts,
    checkpoint_epoch,
)
from ccg_models.input_contract import ModelInputContract

logger = logging.getLogger(__name__)


def _top1_val_ppg_average(top1_accuracy: float, normalized_val_ppg: float) -> float:
    """把 top1 与独立验证集 PPG（已归一）合成主评分。"""
    return (float(top1_accuracy) + float(normalized_val_ppg)) / 2.0


def _best_metric_key(
    metrics: dict[str, float],
    *,
    ppg_enabled: bool,
) -> tuple[float, float, float, float]:
    """按主评分、top1、top3、value loss 构造可直接比较的排序键。"""
    score = (
        metrics["top1_val_ppg_average"]
        if ppg_enabled
        else metrics["top1_accuracy"]
    )
    return (
        float(score),
        float(metrics["top1_accuracy"]),
        float(metrics["top3_accuracy"]),
        -float(metrics.get("value_preference_loss", 0.0)),
    )


def _epoch_checkpoint_name(epoch: int, metrics: dict[str, float]) -> str:
    """生成包含本轮 PPG 的 checkpoint 文件名。"""
    ppg = metrics.get("val_ppg")
    if ppg is None:
        return f"epoch_{epoch:03d}.pt"
    return f"epoch_{epoch:03d}_val_ppg_{float(ppg):.2f}.pt"


def _load_resume_checkpoint(path: Path) -> dict[str, object]:
    """读取并校验续训 checkpoint。"""
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"resume checkpoint not found: {path}")
    payload = safe_torch_load(path)
    if not isinstance(payload, Mapping):
        raise TypeError("resume checkpoint must be a mapping")
    return dict(payload)


def _validate_resume_optimizer(checkpoint_run_config: Mapping[str, object], config: RunConfig) -> None:
    """续训必须保持优化器契约，旧 checkpoint 只按历史 AdamW 解释。"""
    saved_optimizer = checkpoint_run_config.get("optimizer", {"name": "adamw"})
    if not isinstance(saved_optimizer, Mapping):
        raise TypeError("resume checkpoint run_config.optimizer must be a mapping")
    saved_name = saved_optimizer.get("name")
    if saved_name not in ("adamw", "muon"):
        raise ValueError("resume checkpoint run_config.optimizer.name must be adamw or muon")
    current_optimizer = asdict(config.optimizer)
    new_training_message = "优化器变更需要开始新训练，不能使用 --action resume。"
    if saved_name != current_optimizer["name"]:
        raise ValueError(
            "resume checkpoint optimizer mismatch: "
            f"checkpoint={saved_name!r} != current={current_optimizer['name']!r}; "
            f"{new_training_message}"
        )
    # AdamW 不使用 Muon 参数；BC 恢复历史学习率与状态，权重衰减取当前配置。
    if saved_name == "adamw":
        return
    for field, current_value in current_optimizer.items():
        if field not in saved_optimizer or saved_optimizer[field] != current_value:
            raise ValueError(
                "resume checkpoint optimizer config mismatch: "
                f"{field}: checkpoint={saved_optimizer.get(field)!r} "
                f"!= current={current_value!r}; {new_training_message}"
            )


def _validate_resume_checkpoint(
    checkpoint: Mapping[str, object],
    *,
    data_spec: DataSpec,
    dataset,
    config: RunConfig,
    input_contract: ModelInputContract,
    force_resume_data_mismatch: bool = False,
) -> tuple[int, bool]:
    """确保续训 checkpoint 与当前数据、模型和归一化契约完全一致。"""
    checkpoint_data_spec = checkpoint.get("data_spec")
    if not isinstance(checkpoint_data_spec, Mapping):
        raise TypeError("resume checkpoint missing data_spec")
    DataSpec.from_dict(dict(checkpoint_data_spec)).assert_compatible_with(data_spec)

    checkpoint_contract = ModelInputContract.from_checkpoint(checkpoint)
    checkpoint_contract.assert_matches_data_spec(data_spec)
    checkpoint_contract.schema.assert_compatible_with(dataset.schema)
    checkpoint_contract.create_skill_vocab().assert_matches(
        input_contract.skill_vocab_entries, context="resume checkpoint",
    )
    if checkpoint_contract.normalizer_contract != input_contract.normalizer_contract:
        raise ValueError("resume checkpoint normalization contract mismatch")

    if ModelConfig.from_saved(checkpoint.get("model_config")) != config.model:
        raise ValueError("resume checkpoint model config mismatch")

    if config.model_variant is not None:
        checkpoint_model_variant = checkpoint.get("model_variant")
        if not isinstance(checkpoint_model_variant, str) or not checkpoint_model_variant.strip():
            raise ValueError("resume checkpoint missing model_variant")
        if checkpoint_model_variant.strip() != config.model_variant:
            raise ValueError(
                "resume checkpoint model variant mismatch: "
                f"{checkpoint_model_variant!r} != {config.model_variant!r}"
            )

    checkpoint_run_config = checkpoint.get("run_config", {})
    if not isinstance(checkpoint_run_config, Mapping):
        raise TypeError("resume checkpoint run_config must be a mapping")
    _validate_resume_optimizer(checkpoint_run_config, config)
    saved_mtp = checkpoint_run_config.get("mtp", {"enabled": False})
    if not isinstance(saved_mtp, Mapping):
        raise TypeError("resume checkpoint run_config.mtp must be a mapping")
    if not isinstance(saved_mtp.get("enabled"), bool):
        raise TypeError("resume checkpoint run_config.mtp.enabled must be a boolean")
    if saved_mtp["enabled"] != config.mtp.enabled:
        raise ValueError("resume checkpoint mtp.enabled mismatch，切换 MTP 需要开始新训练。")
    if config.mtp.enabled:
        saved_depth = saved_mtp.get("depth")
        if isinstance(saved_depth, bool) or not isinstance(saved_depth, int):
            raise TypeError("resume checkpoint run_config.mtp.depth must be an integer")
        if saved_depth != config.mtp.depth:
            raise ValueError("resume checkpoint mtp.depth mismatch，修改 MTP 深度需要开始新训练。")
        if not isinstance(checkpoint.get("mtp_state_dict"), Mapping):
            raise TypeError("resume checkpoint missing mtp_state_dict")

    saved_fp32_gradients = checkpoint_run_config.get("fp32_gradients", False)
    if not isinstance(saved_fp32_gradients, bool):
        raise TypeError("resume checkpoint run_config.fp32_gradients must be a boolean")
    if saved_fp32_gradients != config.fp32_gradients:
        raise ValueError(
            "resume checkpoint fp32_gradients mismatch: "
            f"checkpoint={saved_fp32_gradients!r} != current={config.fp32_gradients!r}; "
            "梯度精度变更需要开始新训练，不能使用 --action resume。"
        )

    mismatch = False
    counts = checkpoint_data_counts(checkpoint)
    for key, saved in zip(("max_files", "validation_files"), counts, strict=True):
        current = getattr(config, key)
        if saved == current:
            continue
        mismatch = True
        message = f"resume checkpoint {key} mismatch: checkpoint={saved!r} != current={current!r}"
        if not force_resume_data_mismatch:
            raise ValueError(message)
        logger.warning("%s; force_resume_data_mismatch=True，使用当前数据份数。", message)

    checkpoint_precision = checkpoint.get("training_precision")
    if checkpoint_precision is not None and str(checkpoint_precision) != config.precision:
        raise ValueError("resume checkpoint training precision mismatch")
    if not isinstance(checkpoint.get("model_state_dict"), Mapping):
        raise TypeError("resume checkpoint missing model_state_dict")
    if not isinstance(checkpoint.get("optimizer_state_dict"), Mapping):
        raise TypeError("resume checkpoint missing optimizer_state_dict")

    return checkpoint_epoch(checkpoint), mismatch


def _restore_scheduler_state(scheduler, checkpoint: Mapping[str, object], *, completed_steps: int) -> None:
    """恢复 scheduler；旧 checkpoint 没有 scheduler 时按已完成 batch 定位。"""
    scheduler_state = checkpoint.get("scheduler_state_dict")
    if isinstance(scheduler_state, Mapping):
        scheduler.load_state_dict(dict(scheduler_state))
        return

    scheduler.last_epoch = int(completed_steps)
    scheduler._step_count = max(1, int(completed_steps) + 1)
    scheduler._last_lr = [group["lr"] for group in scheduler.optimizer.param_groups]


def _checkpoint_metrics(checkpoint: Mapping[str, object]) -> dict[str, float]:
    metrics = checkpoint.get("metrics")
    if not isinstance(metrics, Mapping):
        return {}
    return {str(key): float(value) for key, value in metrics.items()}


def _metric_state_from_checkpoint(
    checkpoint: Mapping[str, object],
    *,
    ppg_enabled: bool,
) -> tuple[tuple[float, float, float, float] | None, dict[str, float]]:
    metrics = checkpoint.get("best_val_metrics")
    if not isinstance(metrics, Mapping):
        metrics = checkpoint.get("metrics")
    if not isinstance(metrics, Mapping):
        return None, {}
    normalized_metrics = {str(key): float(value) for key, value in metrics.items()}
    try:
        key = _best_metric_key(normalized_metrics, ppg_enabled=ppg_enabled)
    except KeyError:
        return None, {}
    return key, normalized_metrics


def _restore_best_state(
    checkpoint: Mapping[str, object],
    resume_path: Path,
    *,
    ppg_enabled: bool,
) -> tuple[tuple[float, float, float, float] | None, dict[str, float]]:
    """恢复 best 指标；兼容尚未保存 best 元数据的 epoch checkpoint。"""
    best_key = checkpoint.get("best_key")
    best_metrics = checkpoint.get("best_val_metrics")
    if isinstance(best_key, (list, tuple)) and len(best_key) == 4 and isinstance(best_metrics, Mapping):
        return (
            tuple(float(value) for value in best_key),
            {str(key): float(value) for key, value in best_metrics.items()},
        )

    best_path = Path(resume_path).resolve().parent / "best.pt"
    if best_path.is_file() and best_path != Path(resume_path).resolve():
        best_checkpoint = _load_resume_checkpoint(best_path)
        restored = _metric_state_from_checkpoint(best_checkpoint, ppg_enabled=ppg_enabled)
        if restored[0] is not None:
            return restored

    return _metric_state_from_checkpoint(checkpoint, ppg_enabled=ppg_enabled)


def _capture_rng_state() -> dict[str, object]:
    state: dict[str, object] = {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(checkpoint: Mapping[str, object]) -> None:
    state = checkpoint.get("rng_state")
    if not isinstance(state, Mapping):
        return
    if state.get("python") is not None:
        random.setstate(state["python"])
    if state.get("torch") is not None:
        torch.set_rng_state(state["torch"])
    cuda_state = state.get("cuda")
    if (
        cuda_state is not None
        and torch.cuda.is_available()
        and torch.cuda.device_count() > 0
    ):
        if not isinstance(cuda_state, (list, tuple)):
            raise ValueError("checkpoint CUDA RNG state must be a list")
        device_count = torch.cuda.device_count()
        if len(cuda_state) != device_count:
            raise ValueError(
                "checkpoint CUDA RNG state device count mismatch: "
                f"checkpoint={len(cuda_state)}, current={device_count}"
            )
        torch.cuda.set_rng_state_all(cuda_state)


def _save_checkpoint(
    path,
    model,
    optimizer,
    epoch,
    config,
    data_spec,
    metrics,
    *,
    input_contract: ModelInputContract,
    scheduler=None,
    best_key: tuple[float, float, float, float] | None = None,
    best_val_metrics: Mapping[str, float] | None = None,
) -> None:
    model_variant = getattr(config, "model_variant", None)
    if not isinstance(model_variant, str) or not model_variant.strip():
        raise ValueError("checkpoint model_variant must be configured before saving")
    model_variant = model_variant.strip()
    model_state = model.state_dict()
    payload = {
        "epoch": epoch,
        "model_state_dict": model_state,
        "optimizer_state_dict": optimizer.state_dict(),
        "model_config": asdict(config.model),
        "data_spec": asdict(data_spec),
        "job_tag": data_spec.job_tag,
        "model_variant": model_variant,
        "input_contract": input_contract.to_dict(),
        "training_precision": config.precision,
        "training_parameter_precision": config.parameter_precision,
        "run_config": stringify_paths(asdict(config)),
        "metrics": metrics,
        "rng_state": _capture_rng_state(),
    }
    if config.mtp.enabled:
        # 回放、导出和 GRPO 仍然严格加载不含训练辅助模块的策略权重。
        payload["model_state_dict"] = {
            key: value for key, value in model_state.items() if not key.startswith("mtp.")
        }
        payload["mtp_state_dict"] = {
            key.removeprefix("mtp."): value
            for key, value in model_state.items() if key.startswith("mtp.")
        }
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    if best_key is not None:
        payload["best_key"] = tuple(float(value) for value in best_key)
    if best_val_metrics is not None:
        payload["best_val_metrics"] = dict(best_val_metrics)
    write_pt(path, payload)
