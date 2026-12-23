"""真实 BF16 checkpoint 的 CUDA padding 验证。"""

from __future__ import annotations

import pytest
from ccg_kernels.pytorch.backend import torch
from ccg_models.input_contract import ModelInputContract
from ccg_models_export.contracts.capacity import CapacityContract
from ccg_models_export.contracts.deployment_profile import DeploymentProfile
from ccg_models_export.export.checkpoint import load_policy
from ccg_models_export.runtime.validation import (
    padding_matrix,
    validate_pytorch_matrix,
)

from tests._onnx_export_fixtures import CHECKPOINT_PATH, _load_current_checkpoint


@pytest.mark.skipif(not CHECKPOINT_PATH.is_file(), reason="real checkpoint artifact is absent")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_real_bf16_checkpoint_padding_matrix_cuda():
    _load_current_checkpoint()
    policy, data_spec, vocab_size, dtype, checkpoint = load_policy(
        CHECKPOINT_PATH,
        precision="bf16",
    )
    profile = DeploymentProfile.load(DeploymentProfile.default_path(data_spec.job_tag))
    contract = CapacityContract(context_capacity=int(checkpoint["model_config"]["context_capacity"]))
    assert vocab_size == len(profile.vocab_entries) + 1
    required_positions = int(checkpoint["model_config"]["context_capacity"])
    assert contract.total_token_count == required_positions
    contract.validate()
    assert torch.cuda.is_bf16_supported()
    results = validate_pytorch_matrix(
        policy,
        data_spec,
        contract,
        state_layout=ModelInputContract.from_checkpoint(checkpoint).schema.state_layout(data_spec.action_keys),
        vocab_size=vocab_size,
        dtype=dtype,
        device=torch.device("cuda"),
    )
    assert [
        (row["scene_valid"], row["history_valid"], row["dead_valid"])
        for row in results
    ] == list(padding_matrix(contract))
    assert any(row["dead_valid"] > 0 for row in results)
    assert all(row["argmax_match"] for row in results)
    assert max(row["max_logit_abs_diff"] for row in results) <= 2.5e-1
