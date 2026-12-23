"""加载 checkpoint 并装配 ONNX 导出所需的部署契约。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

from ccg_contracts.precision import PRECISION_BF16
from ccg_contracts.repetition import repetition_config_from_checkpoint
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.precision import model_dtype
from ccg_kernels.pytorch.serialization import safe_torch_load
from ccg_models.checkpoint import ModelCheckpoint

from ..contracts.capacity import CapacityContract
from ..contracts.deployment_contract import DeploymentContract
from ..contracts.deployment_profile import DeploymentProfile
from ..io.artifacts import file_sha256
from ..policy.onnx_policy import OnnxPolicy
from ..runtime.precision import validate_deployment_logit_softcap
from .context import ExportContracts


def load_policy(
    checkpoint_path: Path,
    *,
    precision: str,
) -> tuple[OnnxPolicy, ModelCheckpoint, torch.dtype, Mapping[str, object]]:
    """只从 checkpoint 读取部署所需字段，不恢复训练状态。"""
    checkpoint = safe_torch_load(checkpoint_path, mmap=True)
    if not isinstance(checkpoint, Mapping):
        raise ValueError("checkpoint must be a mapping")  # noqa: TRY004
    saved = ModelCheckpoint.from_mapping(checkpoint)
    dtype = model_dtype(precision)
    validate_deployment_logit_softcap(saved.config.logit_softcap, precision=precision)
    model = saved.load_model(parameter_dtype=dtype)
    return OnnxPolicy(model, bf16_float_compute=precision == PRECISION_BF16), saved, dtype, checkpoint


def load_policy_contracts(
    *,
    checkpoint_path: Path,
    deployment_profile_path: Path | None,
    precision: str,
) -> ExportContracts:
    """加载 checkpoint、部署 profile 和部署契约。"""
    checkpoint_hash = file_sha256(checkpoint_path)
    policy, saved, dtype, checkpoint = load_policy(
        checkpoint_path,
        precision=precision,
    )
    data_spec, input_contract, vocab_size = saved.data_spec, saved.input_contract, saved.vocab_size
    model_variant = _required_text(checkpoint, "model_variant")
    checkpoint_context_capacity = saved.config.context_capacity
    checkpoint_reset_keep = saved.config.history_reset_keep
    resolved_profile_path = (
        DeploymentProfile.default_path(data_spec.job_tag)
        if deployment_profile_path is None
        else Path(deployment_profile_path).resolve()
    )
    profile = DeploymentProfile.load(resolved_profile_path)
    if profile.job_tag != data_spec.job_tag:
        raise ValueError("deployment profile job differs from checkpoint DataSpec")
    # 统一预算以 checkpoint 为权威，同时为历史重置保留完整状态／动作对。
    measured_scene_max = int(profile.evidence.get("scene_length_max", 0))
    required_context_capacity = measured_scene_max + 2 * checkpoint_reset_keep + 1
    if required_context_capacity > checkpoint_context_capacity:
        raise ValueError(
            "model_config.context_capacity cannot contain the measured scene, "
            "history_reset_keep actions and current state: "
            f"{checkpoint_context_capacity} < {required_context_capacity} "
            f"(scene_length_max={measured_scene_max}, history_reset_keep={checkpoint_reset_keep})"
        )
    capacity_report = profile.to_capacity_report(
        context_capacity=checkpoint_context_capacity,
        vocab_entries=input_contract.skill_vocab_entries,
    )
    contract = CapacityContract(
        context_capacity=checkpoint_context_capacity,
    )
    deployment_contract = DeploymentContract.create(
        precision=precision,
        capacity=contract,
        data_spec=data_spec,
        input_contract=input_contract,
        model_config=saved.config,
        repetition_config=asdict(repetition_config_from_checkpoint(checkpoint)),
        vocab_entries=input_contract.skill_vocab_entries,
        capacity_report=capacity_report,
        embedding_vocab_size=vocab_size,
    )
    contract_payload = deployment_contract.to_dict()
    contract_sha256 = contract_payload["signatures"]["deployment_contract_sha256"]
    return ExportContracts(
        checkpoint_hash=checkpoint_hash,
        policy=policy,
        data_spec=data_spec,
        vocab_size=vocab_size,
        dtype=dtype,
        model_variant=model_variant,
        resolved_profile_path=resolved_profile_path,
        capacity_report=capacity_report,
        contract=contract,
        deployment_contract=deployment_contract,
        contract_payload=contract_payload,
        contract_sha256=contract_sha256,
    )


def _required_text(payload: Mapping[str, object], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"checkpoint missing {key}")
    return value.strip()
