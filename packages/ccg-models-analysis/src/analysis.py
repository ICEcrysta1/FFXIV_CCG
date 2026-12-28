"""模型自主战斗序列、表征分析和损失地形。"""

from __future__ import annotations

import gc
from dataclasses import asdict
from pathlib import Path

from ccg_config.json import write_json
from ccg_contracts.policy import (
    load_policy_config,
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
from .outputs.loss_landscape import plot_loss_landscape, validate_loss_landscape_options
from .outputs.pca_layers import plot_layer_pca
from .outputs.skill_embedding import plot_skill_embedding
from .plotting import configure_matplotlib


def generate_analysis(
    *,
    checkpoint: Path | None,
    model_config: Path | None,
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
    """生成合成场景的动作序列、分析图和元数据。"""
    landscape_enabled = loss_landscape or loss_landscape_only
    if not loss_landscape_only:
        if max_tokens <= 0:
            raise ValueError("max tokens must be positive")
        if attention_steps <= 0:
            raise ValueError("attention steps must be positive")
    if landscape_enabled:
        validate_loss_landscape_options(
            resolution=loss_landscape_resolution, radius=loss_landscape_radius, batch_size=batch_size,
        )
    landscape_samples = max_samples if loss_landscape_max_samples is None else loss_landscape_max_samples
    limits = [landscape_samples] if loss_landscape_only else [max_samples]
    if loss_landscape and not loss_landscape_only:
        limits.append(landscape_samples)

    configure_matplotlib()
    model_config_path, job_tag, model_variant = resolve_policy_model(model_config)
    raw_config = load_policy_config(model_config_path)
    checkpoint_path = checkpoint or resolve_policy_checkpoint_path(resolve_policy_output_dir(raw_config))
    runtime = load_model_analysis_context(
        checkpoint_path=checkpoint_path,
        job_tag=job_tag,
        model_variant=model_variant,
        output_dir=output,
        device_name=device,
        precision=resolve_policy_precision(raw_config),
        batch_size=batch_size,
        max_samples=0 if min(limits) <= 0 else max(limits),
    )
    sequence_path = output / "action_sequences.json"
    write_json(sequence_path, {
        "checkpoint": str(runtime.checkpoint_path),
        "job_tag": runtime.data_spec.job_tag,
        "scenarios": [asdict(scenario) for scenario in runtime.scenarios],
    })
    outputs = [sequence_path]
    retained_samples = len(runtime.dataset)
    metadata = {
        "checkpoint": str(runtime.checkpoint_path),
        "model_config": str(model_config_path),
        "job_tag": runtime.data_spec.job_tag,
        "device": str(runtime.device),
        "precision": runtime.precision,
        "rollout_batch_size": runtime.rollout_batch_size,
        "num_samples": 0,
        "retained_samples": retained_samples,
        "num_actions": runtime.data_spec.num_actions,
        "state_dim": runtime.data_spec.state_dim,
        "scene_dim": runtime.data_spec.scene_dim,
        "skill_feature_dim": runtime.data_spec.skill_feature_dim,
        "sample_source": "benchmark_mixed_self_rollout",
        "analysis_scenario_id": runtime.scenarios[0].id,
        "action_sequence_path": str(sequence_path),
        "scenarios": [
            {"id": scene.id, "duration_seconds": scene.duration_seconds, "base_gcd_seconds": scene.base_gcd_seconds,
             "decision_count": len(scene.actions), "sample_count": scene.sample_count}
            for scene in runtime.scenarios
        ],
    }
    if not loss_landscape_only:
        context = extract_layer_features(runtime, max_samples=max_samples, max_tokens=max_tokens, batch_size=batch_size)
        outputs.extend(plot_hidden_statistics(context))
        outputs.extend(plot_layer_pca(context))
        outputs.extend(plot_standard_attention_outputs(context, steps=attention_steps))
        outputs.append(plot_skill_embedding(context))
        outputs.extend(plot_history_embeddings(context, batch_size=batch_size))
        metadata.update(
            num_samples=len(context.dataset),
            layer_count=len(context.layer_vectors),
            layer_token_counts=[len(values) for values in context.layer_vectors],
            layer_current_state_counts=[len(context.decision_metadata["step_index"])] * len(context.layer_vectors),
        )
        del context
    landscape_sample_count = 0
    if landscape_enabled:
        landscape_sample_count = min(landscape_samples, retained_samples) if landscape_samples > 0 else retained_samples
        gc.collect()
        if runtime.device.type == "cuda":
            torch.cuda.empty_cache()
        outputs.extend(plot_loss_landscape(
            runtime, resolution=loss_landscape_resolution, radius=loss_landscape_radius,
            max_samples=landscape_samples, batch_size=batch_size, seed=loss_landscape_seed,
        ))
    metadata["loss_landscape"] = {
        "enabled": landscape_enabled,
        "resolution": loss_landscape_resolution,
        "radius": loss_landscape_radius,
        "max_samples": landscape_samples if landscape_enabled else None,
        "sample_count": landscape_sample_count,
        "seed": loss_landscape_seed,
    }
    metadata["outputs"] = [str(path) for path in outputs]
    metadata_path = output / "analysis_metadata.json"
    write_json(metadata_path, metadata)
    return [*outputs, metadata_path]
