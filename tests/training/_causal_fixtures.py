"""不依赖 Rust 状态机、运行期职业 YAML 的微型因果模型测试契约。"""

from __future__ import annotations

from dataclasses import asdict

import torch
from ccg_config.normalization import NormalizerConfig
from ccg_config.policy import ModelConfig
from ccg_contracts.data_spec import DataSpec
from ccg_contracts.output import CANONICAL_CONTEXT_SCHEMA_VERSION, SKILL_STATE_FIELDS
from ccg_contracts.schema import (
    TRAINING_SAMPLE_SCHEMA_VERSION,
    SceneWindowSchema,
    StateFeatureGroup,
    StateFeatureLayout,
    TrainingSchema,
)
from ccg_contracts.skill_vocab import SkillVocab
from ccg_data.encoding.normalizer import NORMALIZER_CONTRACT_VERSION, Normalizer
from ccg_models.input_contract import ModelInputContract


def make_data_spec(**overrides) -> DataSpec:
    values = {
        "job_tag": "black_mage",
        "num_actions": 2,
        "base_state_dim": 4,
        "scene_dim": 4,
        "skill_feature_dim": 2,
        "num_scene_types": 1,
        "action_keys": ("first", "second"),
        "skill_feature_names": ("kind", "potency"),
        "action_to_vocab_id": (1, 2),
        "action_is_gcd": (True, True),
    }
    values.update(overrides)
    values.setdefault("state_dim", values["base_state_dim"] + 2 * len(SKILL_STATE_FIELDS) * values["num_actions"])
    return DataSpec(**values)


def make_state_groups(base_groups, action_keys=("first", "second")):
    """小型测试契约显式保留基础列与两段完整技能列。"""
    return (
        *(StateFeatureGroup(key, f"{key}_feature_keys", tuple(keys), "anchored_delta")
          for key, keys in base_groups.items()),
        StateFeatureGroup("skill_state", "skill_state_feature_keys",
                          tuple(f"{snapshot}.{key}.{field}" for snapshot in ("previous_action_after", "request_state")
                                for key in action_keys for field in SKILL_STATE_FIELDS),
                          "absolute_numeric"),
    )


def make_batch(data_spec=None, *, batch_size=1, history_length=2, scene_length=1,
               dtype=torch.float32) -> dict[str, object]:
    spec = data_spec or make_data_spec()
    return {
        "history_skill_ids": torch.ones((batch_size, history_length), dtype=torch.long),
        "history_skill_features": torch.zeros((batch_size, history_length, spec.skill_feature_dim), dtype=dtype),
        "history_state_vectors": torch.zeros((batch_size, history_length, spec.state_dim), dtype=dtype),
        "history_state_null_mask": torch.zeros((batch_size, history_length, spec.base_state_dim), dtype=torch.bool),
        "history_state_reset_mask": (torch.arange(history_length).reshape(1, -1, 1) == 0).expand(batch_size, -1, spec.base_state_dim),
        "history_mask": torch.ones((batch_size, history_length), dtype=torch.bool),
        "history_dead_positions": torch.empty((batch_size, 0), dtype=torch.long),
        "history_dead_mask": torch.empty((batch_size, 0), dtype=torch.bool),
        "current_state_vectors": torch.zeros((batch_size, spec.state_dim), dtype=dtype),
        "current_state_null_mask": torch.zeros((batch_size, spec.base_state_dim), dtype=torch.bool),
        "current_state_reset_mask": torch.full((batch_size, spec.base_state_dim), history_length == 0, dtype=torch.bool),
        "scene_vectors": torch.zeros((batch_size, scene_length, spec.scene_dim), dtype=dtype),
        "scene_types": torch.zeros((batch_size, scene_length), dtype=torch.long),
        "scene_mask": torch.ones((batch_size, scene_length), dtype=torch.bool),
        "action_legal_mask": torch.ones((batch_size, spec.num_actions), dtype=torch.bool),
        "action_values": torch.ones((batch_size, spec.num_actions), dtype=dtype),
        "action_keys": [list(spec.action_keys) for _ in range(batch_size)],
        "history_action_keys": [[spec.action_keys[0]] * history_length for _ in range(batch_size)],
        "label_index": torch.zeros((batch_size,), dtype=torch.long),
        "label_action_key": [spec.action_keys[0]] * batch_size,
    }


def make_input_contract(data_spec=None, *, vocab_size=None) -> ModelInputContract:
    spec = data_spec or make_data_spec()
    if spec.scene_dim and spec.scene_dim < 3:
        raise ValueError("scene test contract requires the three time fields")
    keys = ("start_offset_seconds", "end_offset_seconds", "duration_seconds",
            *(f"feature_{index}" for index in range(max(0, spec.scene_dim - 3))))
    windows = () if not spec.scene_dim else (SceneWindowSchema.from_feature_keys(
        context_key="targetable_window_context", feature_keys=keys, scene_type_id=0,
    ),)
    schema = TrainingSchema(serialization_format="test", sample_schema_version=TRAINING_SAMPLE_SCHEMA_VERSION,
                            context_schema_version=CANONICAL_CONTEXT_SCHEMA_VERSION, scene_context_mode="absolute",
                            scene_windows=windows,
                            state_groups=make_state_groups({"player_state": (
                                "request_state.time_seconds",
                                *(f"field_{index}" for index in range(1, spec.base_state_dim)),
                            )}, spec.action_keys),
                            state_snapshots=("previous_action_after", "request_state"),
                            skill_history_fields=("kind", "potency"))
    normalizer = Normalizer.from_contract({
        "version": NORMALIZER_CONTRACT_VERSION, "job_tag": spec.job_tag,
        "config": asdict(NormalizerConfig()), "resource_limits": {}, "status_limits": {},
        "resource_time_fields": (),
        "skill_charge_limits": {key: 1 if key == "ogcd_wait" else 2 for key in spec.action_keys},
    })
    normalizer.register_schema(schema)
    vocab_size = vocab_size or max(spec.action_to_vocab_id) + 1
    vocab = SkillVocab.from_entries([(1000 + row, row) for row in range(1, vocab_size)])
    return ModelInputContract.from_training(data_spec=spec, schema=schema, normalizer=normalizer, skill_vocab=vocab)


def make_checkpoint(data_spec=None, config=None, *, model_state_dict=None) -> dict[str, object]:
    spec = data_spec or make_data_spec()
    config = config or ModelConfig(d_model=8, n_layers=1, n_heads=2,
                                  num_kv_heads=1, ff_dim=16, dropout=0.0)
    embedding = (model_state_dict or {}).get("input_encoder.skill_embed.weight")
    vocab_size = None if embedding is None else int(embedding.shape[0])
    return {"model_config": asdict(config), "data_spec": asdict(spec),
            "input_contract": make_input_contract(spec, vocab_size=vocab_size).to_dict(),
            "model_state_dict": {} if model_state_dict is None else model_state_dict}


def make_state_layout(actions=("ice", "fire", "wait")):
    return StateFeatureLayout(
        make_state_groups({"player_state": ("previous_action_after.mp", "request_state.time_seconds")}, actions),
        ("previous_action_after", "request_state"), actions,
    )
