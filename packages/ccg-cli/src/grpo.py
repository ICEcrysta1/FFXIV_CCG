"""从 BC 或 GRPO 权重启动后训练，命令行参数覆盖 YAML 配置。"""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

from ccg_config.grpo import load_grpo_run_config
from ccg_config.policy import (
    resolve_policy_checkpoint_path,
    resolve_policy_device,
    resolve_policy_model_config_path,
    resolve_policy_model_identity,
)
from ccg_config.project import resolve_project_path
from ccg_data.cache.prepared_sources import load_training_sources
from ccg_training.grpo.trainer import run_grpo_training

logger = logging.getLogger(__name__)


def run(
    *,
    config: Path | None,
    checkpoint: Path | None,
    raw_data_dir: Path | None,
    max_files: int | None,
    output_dir: Path | None,
    device: str | None,
    precision: str | None,
    **overrides,
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    config_path = resolve_policy_model_config_path(config)
    policy, grpo = load_grpo_run_config(config_path)
    job_tag, model_variant = resolve_policy_model_identity(config_path)
    if max_files is not None and max_files < 1:
        raise ValueError("--max-files must be >= 1")
    # 默认权重和监控目录始终基于 BC 配置，独立于本次后训练的输出目录。
    checkpoint_path = (
        resolve_project_path(checkpoint) if checkpoint is not None else resolve_policy_checkpoint_path(policy.output_dir)
    )
    output_dir = resolve_project_path(output_dir) if output_dir is not None else None
    run_config = replace(
        policy,
        job_tag=job_tag,
        model_variant=model_variant,
        max_files=max_files if max_files is not None else policy.max_files,
        output_dir=output_dir or policy.output_dir,
        raw_data_dir=resolve_project_path(raw_data_dir) if raw_data_dir is not None else policy.raw_data_dir,
    )
    grpo = replace(grpo, **{name: value for name, value in overrides.items() if value is not None})
    logger.info(
        "GRPO 真实场景数量上限: %s（来源: %s）",
        "全部有效文件" if run_config.max_files is None else run_config.max_files,
        "--max-files" if max_files is not None else "training.max_files",
    )
    result = run_grpo_training(
        run_config,
        grpo=grpo,
        checkpoint_path=checkpoint_path,
        raw_paths=load_training_sources(run_config),
        output_dir=output_dir,
        tensorboard_output_dir=policy.output_dir,
        device_name=resolve_policy_device(device),
        precision=precision,
    )
    print(result["final_checkpoint"])
