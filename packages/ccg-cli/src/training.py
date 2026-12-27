"""读取 BC 训练配置并应用命令行覆盖。"""

from __future__ import annotations

import argparse
import logging
from dataclasses import replace

from ccg_config.project import resolve_project_path
from ccg_contracts.policy import (
    resolve_policy_checkpoint_path,
    resolve_policy_device,
    resolve_policy_model,
)
from ccg_contracts.tensorboard import resolve_tensorboard_root
from ccg_data.cache.prepared_sources import load_training_sources
from ccg_tensorboard import server as tensorboard_server
from ccg_training.bc.config import load_run_config
from ccg_training.bc.trainer import run_training

logger = logging.getLogger(__name__)


def run(args: argparse.Namespace, *, resume: bool) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    config_path, job_tag, model_variant = resolve_policy_model(args.config)
    config = load_run_config(config_path)
    max_files = args.max_files if args.max_files is not None else config.max_files
    if max_files is not None and max_files < 1:
        raise ValueError("--max-files must be >= 1")
    config = replace(
        config, job_tag=job_tag, model_variant=model_variant,
        raw_data_dir=args.raw_data_dir if args.raw_data_dir is not None else config.raw_data_dir,
        max_files=max_files,
    )
    resume_path = None
    if resume:
        resume_path = (
            resolve_project_path(args.checkpoint) if args.checkpoint is not None
            else resolve_policy_checkpoint_path(config.output_dir)
        )
        if not resume_path.is_file():
            raise ValueError(f"checkpoint 不存在：{resume_path}")
    logger.info(
        "输入 JSON 数量上限: %s（来源: %s）",
        "全部有效文件" if max_files is None else max_files,
        "--max-files" if args.max_files is not None else "training.max_files",
    )
    event_root = resolve_tensorboard_root(config.output_dir, model_variant)
    with tensorboard_server.training_monitor(config.tensorboard, event_root):
        result = run_training(
            config,
            raw_paths=load_training_sources(config),
            output_dir=args.output_dir,
            max_epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            device_name=resolve_policy_device(args.device),
            resume_path=resume_path,
        )
    spec = result["data_spec"]
    logger.info(
        "训练完成: job=%s model_variant=%s actions=%d state_dim=%d scene_dim=%d skill_dim=%d output=%s",
        spec.job_tag,
        config.model_variant,
        spec.num_actions,
        spec.state_dim,
        spec.scene_dim,
        spec.skill_feature_dim,
        result["output_dir"],
    )
