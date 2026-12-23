"""GRPO 自回归采样与训练决策记录。"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from ccg_kernels.pytorch.backend import torch
from ccg_kernels.sampling.top_p import LOG_PROB_EPSILON
from ccg_models_replay.config import AutoregressiveReplayConfig
from ccg_models_replay.replay import AutoregressiveReplay, AutoregressiveReplaySession

from .storage import GrpoDecision


def _detach_batch_to_cpu(batch: Mapping[str, object]) -> dict[str, object]:
    """把 rollout 输入脱离 GPU/推理 tensor，等待后续 minibatch 重组。

    ``torch.inference_mode`` 产生的 tensor 即使调用 ``clone`` 仍会保留
    inference 标记；这里显式关闭该模式，保证后续 GRPO 训练前向可以为
    collated batch 构建正常的 autograd 图。
    """
    with torch.inference_mode(False):
        return {
            key: value.detach().to(device="cpu", copy=True)
            if isinstance(value, torch.Tensor)
            else deepcopy(value)
            for key, value in batch.items()
        }


def _ppg_from_result(result) -> float:
    """读取状态机执行轨迹的 PPG，禁止退回动作预演或单步威力。"""
    if result.ppg is None:
        raise RuntimeError("GRPO rollout did not produce PPG")
    return float(result.ppg)


def _run_scene_rollout(
    replay_config: AutoregressiveReplayConfig,
    *,
    scene_json_path: Path,
    temperature: float,
    record_decisions: bool,
    session: AutoregressiveReplaySession,
    sampling_seed: int | None = None,
):
    config = replace(
        replay_config,
        scene_json_path=Path(scene_json_path),
        temperature=float(temperature),
    )
    decisions: list[GrpoDecision] = []

    def record(batch, context_metadata, action_keys, index, probability):
        decisions.append(GrpoDecision(
            batch=_detach_batch_to_cpu(batch),
            context_metadata=context_metadata,
            action_keys=tuple(action_keys),
            action_index=index,
            old_logprob=float(torch.log(probability.clamp_min(LOG_PROB_EPSILON)).item()),
        ))

    replay = AutoregressiveReplay(
        config, session=session, sampling_seed=sampling_seed,
        record_decision=record if record_decisions else None,
    )
    with torch.inference_mode():
        result = replay.run()
    return result, tuple(decisions)
