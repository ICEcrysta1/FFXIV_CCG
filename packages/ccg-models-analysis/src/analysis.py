"""模型表征分析、损失地形和元数据导出。"""

from __future__ import annotations

import gc
from pathlib import Path

import torch
from ccg_runtime.json_io import atomic_write_json

from common.policy.config import (
    resolve_policy_cache_dir,
    resolve_policy_checkpoint_path,
    resolve_policy_model_config_path,
    resolve_policy_model_job_tag,
    resolve_policy_model_variant,
    validate_policy_model_variant,
)
from common.pytorch.serialization import safe_torch_load
from training.config import load_run_config

from .common import (
    configure_matplotlib,
    load_analysis_context,
    load_loss_landscape_context,
)
from .outputs import (
    plot_hidden_statistics,
    plot_history_embeddings,
    plot_layer_pca,
    plot_loss_landscape,
    plot_skill_embedding,
    plot_standard_attention_outputs,
)


def generate_analysis(
    *,
    checkpoint: Path | None,
    model_config: Path | None,
    raw_json: Path | None,
    output: Path,
    max_samples: int,
    max_tokens: int,
    batch_size: int,
    loss_landscape: bool,
    loss_landscape_only: bool,
    loss_landscape_resolution: int,
    loss_landscape_radius: float,
    loss_landscape_max_samples: int | None,
    loss_landscape_seed: int,
    attention_steps: int,
    device: str,
) -> list[Path]:
    """生成分析图和元数据，按输出顺序返回文件路径。"""
    configure_matplotlib()
    model_config_path = resolve_policy_model_config_path(model_config)
    checkpoint_path = checkpoint or resolve_policy_checkpoint_path(model_config_path)
    run_config = load_run_config(model_config_path)
    job_tag = resolve_policy_model_job_tag(model_config_path)
    model_variant = resolve_policy_model_variant(model_config_path)
    checkpoint_payload = safe_torch_load(checkpoint_path)
    if not isinstance(checkpoint_payload, dict):
        raise TypeError(f"checkpoint must be a mapping: {checkpoint_path}")
    validate_policy_model_variant(
        checkpoint_payload,
        model_variant,
        artifact_name="checkpoint",
    )
    context_options = {
        "checkpoint_path": checkpoint_path,
        "raw_root": run_config.raw_data_dir,
        "cache_dir": resolve_policy_cache_dir(job_tag),
        "max_history": None,
        "cache_shard_size": run_config.compiled_cache_shard_size,
        "cache_max_shards": run_config.compiled_cache_max_shards,
        "output_dir": output,
        "device_name": "cuda" if device == "auto" else device,
        "precision": run_config.precision,
    }
    landscape_samples = max_samples if loss_landscape_max_samples is None else loss_landscape_max_samples
    landscape_options = {
        "resolution": loss_landscape_resolution,
        "radius": loss_landscape_radius,
        "max_samples": landscape_samples,
        "batch_size": batch_size,
        "seed": loss_landscape_seed,
    }
    if loss_landscape_only:
        context = load_loss_landscape_context(source_path=raw_json, **context_options)
        return plot_loss_landscape(context, **landscape_options)
    context = load_analysis_context(
        source_path=raw_json,
        max_samples=max_samples,
        max_tokens=max_tokens,
        batch_size=batch_size,
        **context_options,
    )
    outputs = []
    outputs.extend(plot_hidden_statistics(context))
    outputs.extend(plot_layer_pca(context))
    outputs.extend(plot_standard_attention_outputs(context, steps=attention_steps))
    outputs.append(plot_skill_embedding(context))
    outputs.extend(plot_history_embeddings(context, batch_size=batch_size))
    metadata = {
        "checkpoint": str(context.checkpoint_path),
        "model_config": str(model_config_path),
        "raw_json": str(context.source_path),
        "job_tag": context.data_spec.job_tag,
        "device": str(context.device),
        "precision": context.precision,
        "num_samples": min(max_samples, len(context.dataset)) if max_samples > 0 else len(context.dataset),
        "num_actions": context.data_spec.num_actions,
        "state_dim": context.data_spec.state_dim,
        "scene_dim": context.data_spec.scene_dim,
        "skill_feature_dim": context.data_spec.skill_feature_dim,
        "layer_count": len(context.layer_vectors),
        "layer_token_counts": [len(values) for values in context.layer_vectors],
        "layer_current_state_counts": [int(mask.sum()) for mask in context.layer_current_state_masks],
    }
    if loss_landscape:
        source_path = context.source_path
        analysis_device = context.device
        # loss 仍属于同一次导出，但不应继承 hidden/PCA/attention 的重对象。
        # 先释放完整上下文，再以同一 YAML precision 加载轻量模型和 dataset。
        del context
        gc.collect()
        if analysis_device.type == "cuda":
            torch.cuda.empty_cache()
        loss_context = load_loss_landscape_context(source_path=source_path, **context_options)
        outputs.extend(plot_loss_landscape(loss_context, **landscape_options))
        del loss_context
        gc.collect()
        if analysis_device.type == "cuda":
            torch.cuda.empty_cache()
    metadata["loss_landscape"] = {
        "enabled": loss_landscape,
        "resolution": loss_landscape_resolution,
        "radius": loss_landscape_radius,
        "max_samples": landscape_samples if loss_landscape else None,
        "seed": loss_landscape_seed,
    }
    metadata["outputs"] = [str(path) for path in outputs]
    metadata_path = output / "analysis_metadata.json"
    atomic_write_json(metadata_path, metadata)
    return [*outputs, metadata_path]
