"""ONNX 导出与回放测试共用的 checkpoint 和部署画像。"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pytest
from ccg_config.json import write_json
from ccg_config.versions import (
    DEPLOYMENT_PROFILE_VERSION,
    INPUT_CONTRACT_VERSION,
)
from ccg_contracts.data_spec import DataSpec
from ccg_contracts.policy import ModelConfig
from ccg_contracts.schema import (
    SceneWindowSchema,
    TrainingSchema,
)
from ccg_contracts.skill_vocab import SkillVocab
from ccg_data.encoding.normalizer import Normalizer
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.serialization import safe_torch_load, write_pt
from ccg_models.input_contract import ModelInputContract
from ccg_models.model import CausalPolicyModel

from .model import make_state_groups

CHECKPOINT_PATH = Path("artifacts/checkpoints/black_mage/artzip_bc/best.pt")


def _load_current_checkpoint() -> dict[str, object]:
    """仅用当前输入契约的真实 checkpoint 验收导出。"""
    checkpoint = safe_torch_load(CHECKPOINT_PATH)
    contract = checkpoint.get("input_contract")
    if not isinstance(contract, dict) or contract.get("version") != INPUT_CONTRACT_VERSION:
        pytest.skip("real checkpoint does not use the current model input contract")
    return checkpoint


def _write_small_checkpoint(
    path: Path, *, activation: str = "gelu", full_attention_residuals: bool = False,
    qk_norm_scale: float = 1.2, logit_softcap: float = 15.0,
) -> tuple[DataSpec, ModelInputContract]:
    data_spec = DataSpec(
        job_tag="black_mage",
        num_actions=3,
        base_state_dim=3,
        state_dim=21,
        scene_dim=3,
        skill_feature_dim=2,
        num_scene_types=4,
        action_keys=("fire_iii", "fire_iv", "blizzard_iii"),
        action_to_vocab_id=(2, 4, 1),
        action_is_gcd=(True, True, True),
        skill_feature_names=("potency", "cast_time.seconds"),
    )
    config = ModelConfig(
        d_model=16,
        n_layers=2,
        n_heads=2,
        ff_dim=32,
        dropout=0.0,
        context_capacity=12,
        history_reset_keep=4,
        transformer_activation=activation,
        full_attention_residuals=full_attention_residuals,
        qk_norm_scale=qk_norm_scale,
        logit_softcap=logit_softcap,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20260813)
        model = CausalPolicyModel(data_spec, config, vocab_size=8).eval()
        # 模拟训练后的四路混合；真实导出必须使用 checkpoint 中的权重。
        with torch.no_grad():
            # 保存独立头训练后的值，恢复时不得重新拷贝输入 embedding。
            model.output_head.weight[0].add_(0.125)
            if not full_attention_residuals:
                for index, module in enumerate(model.encoder.residual_mix):
                    module.scale.copy_(torch.tensor([.2, .4, .3]))
                    module.base.add_(torch.linspace(-.6, .5, 24) * (index + 1))
    normalizer = Normalizer()
    normalizer.configure_job_resources("black_mage")
    scene_windows = tuple(
        SceneWindowSchema.from_feature_keys(
            context_key=f"scene_{scene_type_id}",
            feature_keys=(
                "start_offset_seconds",
                "end_offset_seconds",
                "duration_seconds",
            ),
            scene_type_id=scene_type_id,
        )
        for scene_type_id in range(data_spec.num_scene_types)
    )
    input_contract = ModelInputContract.from_training(
        skill_vocab=SkillVocab.from_entries([(1000 + row, row) for row in range(1, 8)]),
        data_spec=data_spec,
        schema=TrainingSchema(
            scene_context_mode="absolute",
            scene_windows=scene_windows,
            state_groups=make_state_groups({
                "player_state": (
                    "previous_action_after.time_seconds",
                    "request_state.time_seconds",
                    "request_state.mp",
                )
            }, data_spec.action_keys),
            state_snapshots=("previous_action_after", "request_state"),
            skill_history_fields=("skill_key",),
        ),
        normalizer=normalizer,
    )
    write_pt(
        path,
        {
            "data_spec": asdict(data_spec),
            "input_contract": input_contract.to_dict(),
            "model_config": asdict(config),
            "model_variant": "artzip",
            "run_config": {},
            "model_state_dict": model.state_dict(),
            # 部署加载必须忽略这些训练字段。
            "optimizer_state_dict": {"sentinel": torch.tensor(1)},
            "scheduler_state_dict": {"sentinel": torch.tensor(2)},
        },
    )
    return data_spec, input_contract


def _write_small_profile(path: Path) -> None:
    write_json(path, {
        "profile_version": DEPLOYMENT_PROFILE_VERSION,
        "job_tag": "black_mage",
        "vocab_entries": [
            {"raw_skill_id": 1000 + index, "vocab_id": index}
            for index in range(1, 8)
        ],
        "evidence": {
            "method": "test_fixture",
            "scene_length_max": 3,
        },
    })
