"""加载 checkpoint 并装配 ONNX 导出所需的部署契约。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

from ccg_config.precision import PRECISION_BF16
from ccg_config.repetition import repetition_config_from_checkpoint
from ccg_contracts.data_spec import DataSpec
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.precision import model_dtype
from ccg_kernels.pytorch.serialization import safe_torch_load
from ccg_models.input_contract import ModelInputContract

from common.policy.model import CausalPolicyModel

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
) -> tuple[OnnxPolicy, DataSpec, int, torch.dtype, Mapping[str, object]]:
    """只从 checkpoint 读取部署所需字段，不恢复训练状态。"""
    checkpoint = safe_torch_load(checkpoint_path, mmap=True)
    if not isinstance(checkpoint, Mapping):
        raise ValueError("checkpoint must be a mapping")  # noqa: TRY004
    model_config = CausalPolicyModel.checkpoint_model_config(dict(checkpoint))
    dtype = model_dtype(precision)
    validate_deployment_logit_softcap(model_config.logit_softcap, precision=precision)
    data_spec_payload = checkpoint.get("data_spec")
    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(data_spec_payload, Mapping) or not isinstance(state_dict, Mapping):
        raise ValueError(  # noqa: TRY004
            "checkpoint missing data_spec or model_state_dict"
        )
    data_spec = DataSpec.from_dict(dict(data_spec_payload))
    input_contract = ModelInputContract.from_checkpoint(checkpoint)
    input_contract.assert_matches_data_spec(data_spec)
    embedding = state_dict.get("input_encoder.skill_embed.weight")
    if not isinstance(embedding, torch.Tensor) or embedding.ndim != 2:
        raise ValueError("checkpoint missing skill embedding weight")
    vocab_size = int(embedding.shape[0])
    input_contract.assert_matches_embedding(vocab_size)
    if vocab_size < 2:
        raise ValueError("checkpoint vocab_size must be >= 2")
    model = CausalPolicyModel(
        data_spec,
        model_config,
        vocab_size=vocab_size,
    )
    model.load_state_dict(state_dict, strict=True)
    # 输入投影与 HC 保留加载得到的 FP32 权重，主干和输出沿用部署精度。
    model.set_compute_dtype(dtype)
    model.eval()
    return OnnxPolicy(model, bf16_float_compute=precision == PRECISION_BF16), data_spec, vocab_size, dtype, checkpoint


def load_policy_contracts(
    *,
    checkpoint_path: Path,
    deployment_profile_path: Path | None,
    precision: str,
) -> ExportContracts:
    """加载 checkpoint、部署 profile 和部署契约。"""
    checkpoint_hash = file_sha256(checkpoint_path)
    policy, data_spec, vocab_size, dtype, checkpoint = load_policy(
        checkpoint_path,
        precision=precision,
    )
    input_contract = ModelInputContract.from_checkpoint(checkpoint)
    model_config = _required_mapping(checkpoint, "model_config")
    model_variant = _required_text(checkpoint, "model_variant")
    checkpoint_context_capacity = policy.model.config.context_capacity
    checkpoint_reset_keep = policy.model.config.history_reset_keep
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
        model_config=model_config,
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


def _required_mapping(payload: Mapping[str, object], key: str) -> Mapping[str, object]:
    value = payload.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(  # noqa: TRY004
            f"checkpoint missing {key}"
        )
    return value


def _required_text(payload: Mapping[str, object], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"checkpoint missing {key}")
    return value.strip()
