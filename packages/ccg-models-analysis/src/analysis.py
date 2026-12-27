"""模型表征分析、损失地形和元数据导出。"""

from __future__ import annotations

import gc
from pathlib import Path

from ccg_config.json import write_json
from ccg_contracts.policy import (
    load_policy_config,
    parse_compiled_cache_settings,
    policy_training_section,
    resolve_policy_cache_dir,
    resolve_policy_checkpoint_path,
    resolve_policy_model,
    resolve_policy_output_dir,
    resolve_policy_precision,
)
from ccg_kernels.pytorch.backend import torch

from .context import load_model_analysis_context
from .features import extract_layer_features
from .outputs.attention import plot_standard_attention_outputs
from .outputs.hidden_statistics import plot_hidden_statistics
from .outputs.history_embedding import plot_history_embeddings
from .outputs.loss_landscape import plot_loss_landscape
from .outputs.pca_layers import plot_layer_pca
from .outputs.skill_embedding import plot_skill_embedding
from .plotting import configure_matplotlib


def generate_analysis(
    *,
    checkpoint: Path | None,
    model_config: Path | None,
    raw_json: Path,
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
    model_config_path, job_tag, model_variant = resolve_policy_model(model_config)
    raw_config = load_policy_config(model_config_path)
    training = policy_training_section(raw_config)
    shard_size, max_shards = parse_compiled_cache_settings(training)
    checkpoint_path = checkpoint or resolve_policy_checkpoint_path(resolve_policy_output_dir(raw_config))
    runtime = load_model_analysis_context(
        checkpoint_path=checkpoint_path,
        job_tag=job_tag,
        model_variant=model_variant,
        source_path=raw_json,
        cache_dir=resolve_policy_cache_dir(job_tag),
        max_history=None,
        cache_shard_size=shard_size,
        cache_max_shards=max_shards,
        output_dir=output,
        device_name=device,
        precision=resolve_policy_precision(raw_config, training),
    )
    landscape_samples = max_samples if loss_landscape_max_samples is None else loss_landscape_max_samples
    landscape_options = {
        "resolution": loss_landscape_resolution,
        "radius": loss_landscape_radius,
        "max_samples": landscape_samples,
        "batch_size": batch_size,
        "seed": loss_landscape_seed,
    }
    if loss_landscape_only:
        return plot_loss_landscape(runtime, **landscape_options)
    context = extract_layer_features(runtime, max_samples=max_samples, max_tokens=max_tokens, batch_size=batch_size)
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
        "layer_current_state_counts": [len(context.decision_metadata["step_index"])] * len(context.layer_vectors),
    }
    if loss_landscape:
        # 先释放各层表征，损失地形沿用同一份权重和数据。
        del context
        gc.collect()
        if runtime.device.type == "cuda":
            torch.cuda.empty_cache()
        outputs.extend(plot_loss_landscape(runtime, **landscape_options))
    metadata["loss_landscape"] = {
        "enabled": loss_landscape,
        "resolution": loss_landscape_resolution,
        "radius": loss_landscape_radius,
        "max_samples": landscape_samples if loss_landscape else None,
        "seed": loss_landscape_seed,
    }
    metadata["outputs"] = [str(path) for path in outputs]
    metadata_path = output / "analysis_metadata.json"
    write_json(metadata_path, metadata)
    return [*outputs, metadata_path]
