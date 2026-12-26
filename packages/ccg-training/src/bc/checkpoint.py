"""训练 checkpoint 的保存、续训校验和运行状态恢复。"""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

from ccg_contracts.data_spec import DataSpec
from ccg_contracts.policy import ModelConfig, validate_policy_model_variant
from ccg_contracts.training import RunConfig
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.serialization import (
    read_checkpoint_metadata,
    safe_torch_load,
    stringify_paths,
    write_pt,
)
from ccg_models.checkpoint import checkpoint_epoch
from ccg_models.input_contract import ModelInputContract

_TRAINING_SUPERVISION = "dense"


def _top1_val_pps_average(top1_accuracy: float, normalized_val_pps: float) -> float:
    """把 top1 与独立验证集 PPS（已归一）合成主评分。"""
    return (float(top1_accuracy) + float(normalized_val_pps)) / 2.0


def _best_metric_key(
    metrics: dict[str, float],
    *,
    pps_enabled: bool,
) -> tuple[float, float, float, float]:
    """按主评分、top1、top3、value loss 构造可直接比较的排序键。"""
    score = (
        metrics["top1_val_pps_average"]
        if pps_enabled
        else metrics["top1_accuracy"]
    )
    return (
        float(score),
        float(metrics["top1_accuracy"]),
        float(metrics["top3_accuracy"]),
        -float(metrics.get("value_preference_loss", 0.0)),
    )


def _epoch_checkpoint_name(epoch: int, metrics: dict[str, float]) -> str:
    """生成包含本轮 PPS 的 checkpoint 文件名。"""
    pps = metrics.get("val_pps")
    if pps is None:
        return f"epoch_{epoch:03d}.pt"
    return f"epoch_{epoch:03d}_val_pps_{float(pps):.2f}.pt"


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
    # AdamW 不使用 Muon 参数。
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
    config: RunConfig,
    input_contract: ModelInputContract,
) -> int:
    """校验模型输入和训练状态契约，返回已完成的轮次。"""
    checkpoint_data_spec = checkpoint.get("data_spec")
    if not isinstance(checkpoint_data_spec, Mapping):
        raise TypeError("resume checkpoint missing data_spec")
    DataSpec.from_dict(dict(checkpoint_data_spec)).assert_compatible_with(data_spec)

    checkpoint_contract = ModelInputContract.from_checkpoint(checkpoint)
    checkpoint_contract.assert_matches_data_spec(data_spec)
    checkpoint_contract.schema.assert_compatible_with(input_contract.schema)
    checkpoint_contract.create_skill_vocab().assert_matches(
        input_contract.skill_vocab_entries, context="resume checkpoint",
    )
    if checkpoint_contract.normalizer_contract != input_contract.normalizer_contract:
        raise ValueError("resume checkpoint normalization contract mismatch")

    if ModelConfig.from_saved(checkpoint.get("model_config")) != config.model:
        raise ValueError("resume checkpoint model config mismatch")

    if config.model_variant is not None:
        validate_policy_model_variant(checkpoint, config.model_variant, artifact_name="resume checkpoint")

    if checkpoint.get("training_supervision") != _TRAINING_SUPERVISION:
        raise ValueError(
            "resume checkpoint training_supervision mismatch: "
            "密集监督改变了批次划分和优化器步数，请开始新训练。"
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

    checkpoint_precision = checkpoint.get("training_precision")
    if checkpoint_precision is not None and str(checkpoint_precision) != config.precision:
        raise ValueError("resume checkpoint training precision mismatch")
    if not isinstance(checkpoint.get("model_state_dict"), Mapping):
        raise TypeError("resume checkpoint missing model_state_dict")
    if not isinstance(checkpoint.get("optimizer_state_dict"), Mapping):
        raise TypeError("resume checkpoint missing optimizer_state_dict")

    return checkpoint_epoch(checkpoint)


def _metric_state_from_checkpoint(
    checkpoint: Mapping[str, object],
    *,
    pps_enabled: bool,
) -> tuple[tuple[float, float, float, float] | None, dict[str, float]]:
    metrics = checkpoint.get("best_val_metrics")
    if not isinstance(metrics, Mapping):
        metrics = checkpoint.get("metrics")
    if not isinstance(metrics, Mapping):
        return None, {}
    normalized_metrics = {str(key): float(value) for key, value in metrics.items()}
    try:
        key = _best_metric_key(normalized_metrics, pps_enabled=pps_enabled)
    except KeyError:
        return None, {}
    return key, normalized_metrics


def _restore_best_state(
    checkpoint: Mapping[str, object],
    resume_path: Path,
    *,
    pps_enabled: bool,
) -> tuple[tuple[float, float, float, float] | None, dict[str, float]]:
    """恢复 best 指标；兼容尚未保存 best 元数据的 epoch checkpoint。"""
    # 旧排序键不标记评分单位，须按当前指标名重建，缺失 PPS 时重新建立基线。
    if isinstance(checkpoint.get("best_val_metrics"), Mapping):
        return _metric_state_from_checkpoint(checkpoint, pps_enabled=pps_enabled)

    resume_path = resume_path.resolve()
    best_path = resume_path.with_name("best.pt")
    if best_path != resume_path and best_path.is_file():
        best_checkpoint = read_checkpoint_metadata(best_path)
        restored = _metric_state_from_checkpoint(best_checkpoint, pps_enabled=pps_enabled)
        if restored[0] is not None:
            return restored

    return _metric_state_from_checkpoint(checkpoint, pps_enabled=pps_enabled)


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
        "training_supervision": _TRAINING_SUPERVISION,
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
    if best_val_metrics is not None:
        payload["best_val_metrics"] = dict(best_val_metrics)
    write_pt(path, payload)
