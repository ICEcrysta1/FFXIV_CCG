"""模型层特征提取、技能标签和 PCA 投影。"""

from __future__ import annotations

import numpy as np
from ccg_contracts.game import load_project_config
from ccg_kernels.pytorch.backend import torch

from .context import (
    AnalysisContext,
    ModelAnalysisContext,
    analysis_batches,
    select_analysis_samples,
)
from .token_metadata import (
    ANALYSIS_FEATURES,
    ROLE_CURRENT_STATE,
    build_decision_metadata,
)


def skill_name_by_vocab_id(context: AnalysisContext) -> dict[int, str]:
    """按正式职业配置把词表 ID 映射为中文技能名。"""
    if len(context.dataset) == 0:
        raise ValueError("dataset is empty, cannot resolve skill labels")

    project_config = load_project_config(job_tag=context.data_spec.job_tag)
    if project_config.job.key != context.data_spec.job_tag:
        raise ValueError(
            f"loaded config job {project_config.job.key!r} != analysis job "
            f"{context.data_spec.job_tag!r}"
        )

    definitions = (*project_config.system.skills, *project_config.job.skills)
    names_by_raw_id = {definition.game_id: definition.name for definition in definitions}
    # policy 动作不进入 SkillBook，但仍是词表中的正式 token（例如 raw_id=0 的空输出）。
    names_by_raw_id.update({action.raw_id: action.name for action in project_config.policy_actions})
    labels: dict[int, str] = {}
    for vocab_id in range(1, context.vocab.size()):
        raw_skill_id = context.vocab.reverse_lookup(vocab_id)
        labels[vocab_id] = names_by_raw_id.get(
            raw_skill_id,
            f"未知技能({raw_skill_id})",
        )
    return labels


def extract_layer_features(
    runtime: ModelAnalysisContext,
    *,
    max_samples: int,
    max_tokens: int,
    batch_size: int,
) -> AnalysisContext:
    """提取每层的有效 token 表征与对应的动作元数据。"""
    model = runtime.model
    dataset = runtime.dataset
    data_spec = runtime.data_spec
    device = runtime.device
    project_config = load_project_config(job_tag=data_spec.job_tag)
    action_potencies = {
        skill.key: float(skill.potency)
        for skill in (*project_config.system.skills, *project_config.job.skills)
    }
    action_potencies.update((action.key, 0.0) for action in project_config.policy_actions)
    label_potencies = tuple(action_potencies[key] for key in data_spec.action_keys)
    sample_count = min(max_samples, len(dataset)) if max_samples > 0 else len(dataset)
    dataset = select_analysis_samples(dataset, sample_count)
    layer_rows: list[list[np.ndarray]] = [[] for _ in model.encoder.layers]
    role_rows: list[np.ndarray] = []
    metadata_rows = {feature: [] for feature in ANALYSIS_FEATURES}
    collected = 0
    with torch.no_grad():
        for index, batch in enumerate(analysis_batches(dataset, sample_count, batch_size, runtime.batch_encoder)):
            # 随决策进度释放预算，避免前几批的长前缀耗尽全部名额。
            stop = min((index + 1) * batch_size, sample_count)
            remaining = max_tokens * stop // sample_count - collected
            if remaining <= 0:
                continue
            inputs = runtime.encode_batch(batch)
            with runtime.autocast():
                trace = model.trace(inputs, collect_attention=False)
                logits = model.score_hidden(trace.encoded, trace.hidden, inputs)
            encoded = trace.encoded
            rows, columns = np.nonzero(encoded["valid"].cpu().numpy())
            current = columns == encoded["current_state_position"]
            if len(rows) > remaining:
                selected = _analysis_token_indices(current, remaining)
                rows, columns, current = rows[selected], columns[selected], current[selected]
            collected += len(rows)
            positions = (torch.as_tensor(rows, device=device), torch.as_tensor(columns, device=device))
            roles = encoded["role_ids"][positions].cpu().numpy()
            roles[current] = ROLE_CURRENT_STATE
            role_rows.append(roles)
            for layer_index, values in enumerate(layer_rows):
                values.append(trace.layer_hidden[layer_index][positions].float().cpu().numpy())

            metadata = build_decision_metadata(
                batch, layout=runtime.batch_encoder.layout, job_tag=data_spec.job_tag,
                action_potencies=label_potencies, action_is_gcd=data_spec.action_is_gcd,
                logits=logits.float().cpu().numpy(),
            )
            decisions = rows[current]
            for feature, values in metadata.items():
                metadata_rows[feature].append(values[decisions])
            # 在下一批前向前释放各层表征，避免同时持有两批显存。
            del inputs, trace, encoded, logits, positions

    return AnalysisContext(
        checkpoint_path=runtime.checkpoint_path,
        output_dir=runtime.output_dir,
        model=model,
        dataset=dataset,
        data_spec=data_spec,
        vocab=runtime.vocab,
        device=device,
        precision=runtime.precision,
        batch_encoder=runtime.batch_encoder,
        rollout_batch_size=runtime.rollout_batch_size,
        scenarios=runtime.scenarios,
        layer_vectors=[
            _concat_arrays(rows, empty_shape=(0, 0), dtype=np.float32) for rows in layer_rows
        ],
        token_roles=_concat_arrays(role_rows, empty_shape=(0,), dtype=np.int64),
        decision_metadata={
            feature: _concat_arrays(rows, empty_shape=(0,), dtype=object)
            for feature, rows in metadata_rows.items()
        },
    )


def _analysis_token_indices(current_mask: np.ndarray, limit: int) -> np.ndarray:
    """在总 token 限额内保留最新状态，再均匀采样场景和历史。"""
    current = np.flatnonzero(current_mask)
    if len(current) >= limit:
        return current[np.linspace(0, len(current) - 1, limit, dtype=int)]
    others = np.flatnonzero(~current_mask)
    slots = min(limit - len(current), len(others))
    selected = others[np.linspace(0, len(others) - 1, slots, dtype=int)] if slots else np.array([], dtype=int)
    return np.sort(np.concatenate((current, selected)))


def pca_projection(
    values: np.ndarray,
    components: int,
    *,
    device: torch.device | str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """计算 PCA；CPU 路径使用特征协方差分解，避免创建完整左奇异矩阵。"""
    values = np.asarray(values)
    if values.ndim != 2 or values.shape[0] < components:
        raise ValueError(f"PCA requires at least {components} rows, got {values.shape}")

    resolved_device = torch.device(device) if device is not None else None
    if resolved_device is not None and resolved_device.type == "cuda":
        tensor = torch.as_tensor(values, dtype=torch.float32, device=resolved_device)
        centered = tensor - tensor.mean(dim=0, keepdim=True)
        _, singular_values, right_vectors = torch.linalg.svd(centered, full_matrices=False)
        coordinates = centered @ right_vectors[:components].transpose(0, 1)
        variance = singular_values.square()
        total_variance = max(float(variance.sum().item()), np.finfo(np.float32).eps)
        explained = variance[:components] / total_variance
        return (
            coordinates.cpu().numpy(),
            explained.cpu().numpy(),
        )

    centered = np.array(values, dtype=np.float64, copy=True)
    centered -= centered.mean(axis=0, keepdims=True)
    covariance = centered.T @ centered
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    principal_axes = eigenvectors[:, order[:components]]
    coordinates = centered @ principal_axes
    explained = eigenvalues[:components] / max(
        float(eigenvalues.sum()),
        np.finfo(float).eps,
    )
    return coordinates, explained


def _concat_arrays(
    rows: list[np.ndarray],
    *,
    empty_shape: tuple[int, ...],
    dtype: object,
) -> np.ndarray:
    """拼接分析数组；无数据时返回指定形状和 dtype 的空数组。"""
    if not rows:
        return np.zeros(empty_shape, dtype=dtype)
    return np.concatenate(rows, axis=0)
