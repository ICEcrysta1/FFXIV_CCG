"""转换、场景选择和模型回放测试共用的最小缓存与分片。"""

from dataclasses import asdict

import pytest
import torch
from ccg_config.precision import load_precision_config
from ccg_contracts.action_space import ActionSpace
from ccg_contracts.output import CANONICAL_CONTEXT_SCHEMA_VERSION
from ccg_contracts.schema import (
    TRAINING_SAMPLE_SCHEMA_VERSION,
    TRAINING_SOURCE_FORMAT,
    StateFeatureGroup,
    TrainingSchema,
)
from ccg_contracts.skill_vocab import SkillVocab
from ccg_data.cache.compiled_cache import (
    CACHE_FORMAT,
    build_cache_signature,
    cache_path_for_source,
)
from ccg_data.encoding.normalizer import Normalizer
from ccg_runtime.data.json_io import atomic_write_json
from ccg_runtime.pytorch.serialization import safe_torch_load


def _scene_data_spec():
    actions = ActionSpace.from_job_tag("black_mage")
    return {
        "job_tag": "black_mage", "num_actions": len(actions.action_keys), "state_dim": 1 + 6 * len(actions.action_keys), "base_state_dim": 1,
        "scene_dim": 0, "skill_feature_dim": 1, "num_scene_types": 0,
        "action_keys": list(actions.action_keys), "action_to_vocab_id": list(actions.action_to_vocab_id),
        "action_is_gcd": list(actions.action_is_gcd), "skill_feature_names": ["potency"],
    }


def _scene_schema():
    return TrainingSchema(
        serialization_format=TRAINING_SOURCE_FORMAT, sample_schema_version=TRAINING_SAMPLE_SCHEMA_VERSION,
        context_schema_version=CANONICAL_CONTEXT_SCHEMA_VERSION, scene_context_mode="absolute", scene_windows=(),
        state_groups=(
            StateFeatureGroup("player_state", "player_state_feature_keys", ("request_state.time_seconds",), "anchored_delta"),
            StateFeatureGroup("skill_state", "skill_state_feature_keys",
                tuple(f"{prefix}.{key}.{field}" for prefix in ("previous_action_after", "request_state")
                      for key in ActionSpace.from_job_tag("black_mage").action_keys
                      for field in ("available", "current_charges", "next_cooldown_seconds")), "absolute_numeric"),
        ),
        state_snapshots=("previous_action_after", "request_state"),
        skill_history_fields=("potency",),
    )


def _scene_sample():
    actions = _scene_data_spec()
    return {
        "action_keys": actions["action_keys"],
        "current_state_abs_values": torch.zeros(1),
        "current_state_delta_values": torch.zeros(1),
        "current_state_null_mask": torch.zeros(1, dtype=torch.bool),
        "current_state_delta_reset_mask": torch.ones(1, dtype=torch.bool),
        "current_state_skill_state": torch.ones(6 * actions["num_actions"], dtype=torch.float32),
        "history_end": 1, "history_length": 0,
        "scene_vectors": torch.zeros(0, 0), "scene_types": torch.zeros(0, dtype=torch.int32),
        "action_values": torch.ones(actions["num_actions"]),
        "action_legal_mask": torch.ones(actions["num_actions"], dtype=torch.bool),
        "label_index": 0, "label_action_key": actions["action_keys"][0],
    }


@pytest.fixture
def scene_cache(tmp_path):
    """构造可由正式缓存 reader 校验的最小 manifest 和分片。"""
    root = tmp_path / "annotated"
    cache_dir = tmp_path / ".cache"
    normalizer = Normalizer()
    normalizer.ensure_job_resources("black_mage")
    precision = load_precision_config()

    def create(relative, *, invalid=None, legacy=False, cache_normalizer=None):
        source = root / relative
        atomic_write_json(source, {})
        if invalid == "missing":
            return source
        manifest = cache_path_for_source(cache_dir, source)
        if legacy:
            manifest = cache_dir / manifest.name
        manifest.parent.mkdir(parents=True, exist_ok=True)
        shard = manifest.with_suffix(".shard.pt")
        torch.save({"cache_format": CACHE_FORMAT, "samples": [_scene_sample()]}, shard)
        signature = build_cache_signature(
            source, normalizer=normalizer if cache_normalizer is None else cache_normalizer,
            int_dtype=precision.resolve_int_dtype(),
            float_dtype=precision.resolve_float_dtype(), shard_size=768,
        )
        # 有效基线遵守当前 schema 和矩阵形状，使损坏测试能进入各自要覆盖的读取边界。
        bank = {
            "skill_ids": torch.zeros(1, dtype=precision.resolve_int_dtype()),
            "skill_features": torch.zeros(1, 1, dtype=precision.resolve_float_dtype()),
            "state_abs_values": torch.zeros(1, 1, dtype=torch.float32),
            "state_delta_values": torch.zeros(1, 1, dtype=torch.float32),
            "state_null_mask": torch.zeros(1, 1, dtype=torch.bool),
            "state_delta_reset_mask": torch.zeros(1, 1, dtype=torch.bool),
            "state_skill_state": torch.zeros(1, 6 * _scene_data_spec()["num_actions"], dtype=torch.float32),
            "skill_potencies": torch.zeros(1, dtype=precision.resolve_float_dtype()),
            "cumulative_dot_potencies": torch.zeros(1, dtype=precision.resolve_float_dtype()),
            "action_keys": [""],
        }
        actions = _scene_data_spec()
        payload = {
            "cache_format": CACHE_FORMAT, "cache_signature": signature,
            "source_path": str(source.resolve()),
            "schema": asdict(_scene_schema()), "job_tag": "black_mage", "num_samples": 1,
            "num_actions": actions["num_actions"], "skill_feature_names": ["potency"],
            "action_keys": actions["action_keys"], "action_to_vocab_id": actions["action_to_vocab_id"],
            "action_is_gcd": actions["action_is_gcd"], "shard_size": 768,
            "history_bank": bank, "shard_files": [shard.name],
            "history_markers": (),
            "vocab_signature": tuple(SkillVocab.build_from_job_tag("black_mage")),
        }
        if invalid == "stale":
            signature["source_size"] += 1
        elif invalid == "format":
            payload["cache_format"] = "old"
        elif invalid == "job":
            payload["job_tag"] = "machinist"
        elif invalid == "empty":
            payload["num_samples"] = 0
        elif invalid == "shard":
            payload["shard_files"] = ["missing.pt"]
        torch.save(payload, manifest)
        if invalid == "corrupt":
            manifest.write_bytes(b"broken")
        return source

    return root, cache_dir, create


def _cache_with_inactive_vocab(scene_cache):
    _, cache_dir, create = scene_cache
    source = create("FRU/90-100/full_vocab.json.br")
    base = SkillVocab.build_from_job_tag("black_mage")
    vocab = SkillVocab.from_entries([*base, (900001, base.size()), (900002, base.size() + 1)])
    path = cache_path_for_source(cache_dir, source)
    payload = safe_torch_load(path)
    payload["vocab_signature"] = tuple(vocab)
    torch.save(payload, path)
    return source, cache_dir, vocab
