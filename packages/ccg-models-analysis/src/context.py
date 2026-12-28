"""加载分析模型并从合成场景的自回归轨迹采集模型输入。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np
from ccg_benchmark.evaluation import resolve_benchmark_batch_size, rollout_cases
from ccg_benchmark.inputs import BenchmarkBatchEncoder
from ccg_benchmark.suite import load_category_cases
from ccg_contracts.data_spec import DataSpec
from ccg_contracts.game import load_project_config
from ccg_contracts.policy import validate_policy_model_variant
from ccg_contracts.skill_vocab import SkillVocab
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.execution import (
    autocast_context,
    move_batch,
    preferred_torch_device,
)
from ccg_kernels.pytorch.serialization import safe_torch_load
from ccg_models.checkpoint import ModelCheckpoint
from ccg_models.model import CausalPolicyModel
from ccg_models_inference.policy import PolicyInference
from ccg_runtime.engine.backend import InProcessEngine


@dataclass(frozen=True)
class AnalysisAction:
    timestamp: float
    action_key: str


@dataclass(frozen=True)
class AnalysisScenario:
    id: str
    duration_seconds: float
    base_gcd_seconds: float
    ppcd: float
    actions: tuple[AnalysisAction, ...]
    sample_count: int


@dataclass
class ModelAnalysisContext:
    """所有模型分析输出共享的运行时契约。"""

    checkpoint_path: Path
    output_dir: Path
    model: CausalPolicyModel
    dataset: tuple[dict[str, object], ...]
    data_spec: DataSpec
    vocab: SkillVocab
    device: torch.device
    precision: str
    batch_encoder: BenchmarkBatchEncoder
    rollout_batch_size: int
    scenarios: tuple[AnalysisScenario, ...]

    def encode_batch(self, batch):
        """沿用自回归推理的 FP32 上下文编码。"""
        return move_batch(self.batch_encoder.context_encoder.encode(batch), self.device)

    def autocast(self):
        """按设备实际采用的精度执行前向计算。"""
        return autocast_context(self.device, self.precision)


@dataclass
class AnalysisContext(ModelAnalysisContext):
    """需要逐层 hidden/attention 的完整分析上下文。"""

    layer_vectors: list[np.ndarray]
    token_roles: np.ndarray
    decision_metadata: dict[str, np.ndarray]


def select_analysis_samples(dataset: Sequence[dict[str, object]], sample_count: int) -> Sequence[dict[str, object]]:
    if sample_count >= len(dataset):
        return dataset
    indices = np.linspace(0, len(dataset) - 1, sample_count, dtype=int)
    return tuple(dataset[index] for index in indices)


def analysis_batches(
    dataset: Sequence[dict[str, object]], sample_count: int, batch_size: int, encoder: BenchmarkBatchEncoder,
):
    """将同一轨迹采样中的输入和模型选择的动作重新合批。"""
    remaining = iter(select_analysis_samples(dataset, sample_count))
    while rows := list(islice(remaining, batch_size)):
        yield {
            **encoder.collate(rows),
            "label_index": torch.tensor([sample["label_index"] for sample in rows], dtype=torch.long, device="cpu"),
            "step_index": [sample["step_index"] for sample in rows],
        }


def load_model_analysis_context(
    *,
    checkpoint_path: Path,
    job_tag: str,
    model_variant: str,
    output_dir: Path,
    device_name: str,
    precision: str,
    batch_size: int,
    max_samples: int,
) -> ModelAnalysisContext:
    """在 Benchmark 混合场景中自主选技，保留完整序列和分析采样。"""
    batch_size = resolve_benchmark_batch_size(batch_size)
    checkpoint_path = Path(checkpoint_path)
    checkpoint = safe_torch_load(checkpoint_path)
    if not isinstance(checkpoint, Mapping):
        raise TypeError(f"checkpoint must be a mapping: {checkpoint_path}")
    validate_policy_model_variant(checkpoint, model_variant, artifact_name="checkpoint")
    saved = ModelCheckpoint.from_mapping(checkpoint)
    if job_tag != saved.data_spec.job_tag:
        raise ValueError(
            f"configured job_tag {job_tag!r} does not match checkpoint job_tag {saved.data_spec.job_tag!r}"
        )
    device = preferred_torch_device() if device_name in ("auto", "cuda") else torch.device(device_name)
    model, precision = saved.load_model(device=device, precision=precision)
    policy = PolicyInference.from_model(model, data_spec=saved.data_spec, input_contract=saved.input_contract,
                                        precision=precision)
    batch_encoder = BenchmarkBatchEncoder(policy)
    del checkpoint, saved

    cases = load_category_cases("mixed", job_tag=job_tag)
    base_gcd = load_project_config(job_tag=job_tag).system.skill_table_base_gcd
    capacity = min(batch_size, len(cases))
    actions: list[list[AnalysisAction]] = [[] for _ in cases]
    samples: list[dict[str, object]] = []
    last_slot = -1

    def observe(index, _gcd, request, action):
        nonlocal last_slot
        sequence = actions[index]
        sequence.append(AnalysisAction(request.timestamp, policy.data_spec.action_keys[action]))
        if index:
            return
        if max_samples > 0:
            # 图表采样覆盖首场的整段时间轴，包括停手后的恢复。
            slot = min(max_samples - 1, int(request.timestamp * max_samples / cases[0].duration_seconds))
            if slot == last_slot:
                return
            last_slot = slot
        samples.append({
            **{key: value.clone() for key, value in request.batch.items()},
            "label_index": action,
            "step_index": len(sequence),
        })

    with InProcessEngine(job_tag, capacity=capacity) as engine:
        results = rollout_cases(policy, engine, cases, (base_gcd,), capacity, encoder=batch_encoder, on_decision=observe)
    if not samples:
        raise ValueError(f"benchmark scenario {cases[0].id} produced no model decisions")
    scenarios = tuple(
        AnalysisScenario(case.id, case.duration_seconds, result.base_gcd_seconds, result.ppcd,
                         tuple(sequence), len(samples) if index == 0 else 0)
        for index, (case, (result,), sequence) in enumerate(zip(cases, results, actions, strict=True))
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    return ModelAnalysisContext(
        checkpoint_path=checkpoint_path,
        output_dir=output_dir,
        model=model,
        dataset=tuple(samples),
        data_spec=policy.data_spec,
        vocab=batch_encoder.vocab,
        device=policy.input_device,
        precision=policy.precision,
        batch_encoder=batch_encoder,
        rollout_batch_size=capacity,
        scenarios=scenarios,
    )
