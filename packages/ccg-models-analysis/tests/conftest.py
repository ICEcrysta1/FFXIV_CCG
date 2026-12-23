"""模型分析共用的状态结构、绘图上下文和历史编码工厂。"""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
from ccg_contracts.output import CANONICAL_CONTEXT_SCHEMA_VERSION
from ccg_contracts.schema import TRAINING_SAMPLE_SCHEMA_VERSION, TrainingSchema
from ccg_kernels.packing.sequence import build_position_ids
from ccg_kernels.pytorch.backend import nn, torch
from ccg_models_analysis.token_metadata import ROLE_CURRENT_STATE

from common.policy.model.layers.input_encoder import (
    ROLE_SCENE,
    ROLE_SKILL,
    ROLE_STATE,
    build_role_ids,
)
from tests.training._causal_fixtures import make_state_groups


@pytest.fixture
def make_analysis_schema():
    def build(action_keys=("a", "b"), *, include_mp=True):
        player_keys = ("request_state.mp", "request_state.time_seconds") if include_mp else ("request_state.time_seconds",)
        return TrainingSchema(
            serialization_format="test", sample_schema_version=TRAINING_SAMPLE_SCHEMA_VERSION,
            context_schema_version=CANONICAL_CONTEXT_SCHEMA_VERSION, scene_context_mode="absolute",
            scene_windows=(),
            state_groups=make_state_groups({
                "resource_state": ("request_state.astral_fire", "request_state.umbral_ice"),
                "player_state": player_keys,
            }, action_keys),
            state_snapshots=("previous_action_after", "request_state"),
            skill_history_fields=("potency",),
        )

    return build


@pytest.fixture
def make_analysis_context():
    def build(tmp_path):
        roles = np.array([ROLE_SCENE, ROLE_STATE, *([ROLE_CURRENT_STATE] * 4), ROLE_SKILL, ROLE_SCENE])
        vectors = np.array(
            [
                [0.0, 0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 1.0],
                [1.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 1.0],
                [1.0, 0.0, 1.0, 1.0],
                [0.0, 1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0, 1.0],
            ],
            dtype=np.float32,
        )
        features = {
            "step_index": np.arange(2, 6, dtype=float),
            "label_index": np.arange(4),
            "prediction_index": np.array([1, 1, 0, 3]),
            "potency": np.array([290.0, 310.0, 180.0, 0.0]),
            "gcd_type": np.array(["GCD", "GCD", "GCD", "oGCD"]),
            "elemental_state": np.array(["UI3", "UI3", "AF1", "AF1"]),
            "mp_bucket": np.array([0.0, 2500.0, 5000.0, 10000.0]),
            "label_rank": np.arange(1, 5),
            "model_logit": np.arange(4, 0, -1),
        }

        class SkillVocab:
            @staticmethod
            def size():
                return 5

        model = SimpleNamespace(
            input_encoder=SimpleNamespace(skill_embed=nn.Embedding(5, 4)),
        )
        model.input_encoder.skill_embed.weight.data.copy_(torch.arange(20, dtype=torch.float32).reshape(5, 4))
        return SimpleNamespace(
            checkpoint_path=tmp_path / "checkpoint.pt",
            source_path=tmp_path / "data.json",
            output_dir=tmp_path / "plots",
            model=model,
            dataset=[object(), object()],
            data_spec=SimpleNamespace(job_tag="black_mage", action_keys=("fire_iii", "fire_iv")),
            vocab=SkillVocab(),
            device=torch.device("cpu"),
            precision="float32",
            autocast=nullcontext,
            encode_batch=lambda batch: batch,
            layer_vectors=[vectors, vectors + 0.25],
            token_roles=roles,
            decision_metadata=features,
        )

    return build


@pytest.fixture
def make_history_input_encoding():
    def build(skill, state, history_mask, *, scene_length=2):
        """完整编码结果替身：scene/current 占位与交错历史必须可明确区分。"""
        batch_size, history_length, dim = skill.shape
        current = scene_length + 2 * history_length
        tokens = torch.full((batch_size, current + 1, dim), -1000.0)
        state_positions = (scene_length + 2 * torch.arange(history_length)).unsqueeze(0).expand(batch_size, -1)
        skill_positions = state_positions + 1
        tokens.scatter_(1, state_positions.unsqueeze(-1).expand(-1, -1, dim), state)
        tokens.scatter_(1, skill_positions.unsqueeze(-1).expand(-1, -1, dim), skill)
        tokens[:, current] = 1000.0
        scene_mask = torch.ones((batch_size, scene_length), dtype=torch.bool)
        prefix_valid = torch.cat((scene_mask, history_mask.repeat_interleave(2, dim=1)), dim=1)
        valid = torch.cat((prefix_valid, torch.ones((batch_size, 1), dtype=torch.bool)), dim=1)
        return {
            'tokens': tokens, 'padding_mask': ~valid, 'valid': valid, 'prefix_valid': prefix_valid,
            'scene_length': scene_length, 'history_length': history_length,
            'history_token_length': 2 * history_length, 'prefix_length': current,
            'position_ids': build_position_ids(prefix_valid=prefix_valid),
            'role_ids': build_role_ids(scene_mask=scene_mask, history_mask=history_mask, prefix_width=current),
            'history_skill_positions': skill_positions, 'history_state_positions': state_positions,
            'current_state_position': current,
            'current_state_positions': torch.full((batch_size,), current, dtype=torch.long),
        }

    return build
