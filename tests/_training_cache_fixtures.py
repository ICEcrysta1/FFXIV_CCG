"""训练公共层测试共享的 PT/cache 构造辅助。"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from ccg_config.game import ActionKind, SkillBook
from ccg_config.policy import ModelConfig
from ccg_config.project import load_project_config
from ccg_contracts.action_space import ActionSpace
from ccg_contracts.output import CANONICAL_CONTEXT_SCHEMA_VERSION, SKILL_STATE_FIELDS
from ccg_contracts.schema import TRAINING_SAMPLE_SCHEMA_VERSION
from ccg_contracts.skill_vocab import SkillVocab
from ccg_data.cache.compiled_cache import (
    build_cache_signature,
    cache_path_for_source,
)
from ccg_data.dataset import TrainingDataset
from ccg_data.encoding.normalizer import Normalizer
from ccg_fflogs_convert.cache.writer import write_compiled_cache_stream
from ccg_fflogs_convert.source.reader import TrainingSourceReader
from ccg_fflogs_convert.training.history_bank import build_history_bank
from ccg_fflogs_convert.training.replay_samples import build_training_samples
from ccg_fflogs_convert.training.sample_builder import TrainingSampleBuilder
from ccg_kernels.pytorch.backend import torch
from ccg_runtime.data.file_inventory import FileInventory
from ccg_runtime.engine.backend import InProcessEngine

from tests.helpers import build_test_scene_context

_TEST_TRAINING_PAYLOADS: dict[Path, dict[str, object]] = {}


def _build_training_samples(fight_payload: dict[str, object]) -> dict[str, object]:
    """经进程内 Rust 状态机后端构建训练样本，未构建原生扩展时跳过。"""
    from tests.helpers import require_inprocess_backend

    require_inprocess_backend()
    with InProcessEngine("black_mage") as engine, engine.create_backend(max_history=None) as backend:
        return build_training_samples(
            backend,
            SkillBook.from_project_config(load_project_config(job_tag="black_mage")),
            fight_payload,
        )


def make_dataset(source_paths: list[Path], **kwargs) -> TrainingDataset:
    from ccg_kernels.pytorch.precision import load_tensor_dtypes

    precision = load_tensor_dtypes()
    kwargs.setdefault("int_dtype", precision.int_dtype)
    kwargs.setdefault("float_dtype", precision.float_dtype)
    kwargs.setdefault("normalizer", Normalizer())
    kwargs.setdefault("job_tag", "black_mage")
    kwargs.setdefault("expected_action_space", ActionSpace.from_job_tag(kwargs["job_tag"]))
    kwargs.setdefault("context_capacity", ModelConfig.context_capacity)
    if "cache_dir" not in kwargs:
        kwargs["cache_dir"] = source_paths[0].parents[1] / ".cache"
    for source_path in source_paths:
        payload = _TEST_TRAINING_PAYLOADS.get(source_path.resolve())
        if payload is not None:
            write_test_compiled_cache(source_path, payload, kwargs["cache_dir"], kwargs)
    return TrainingDataset(source_paths, **kwargs)


def enabled_black_mage_config(tmp_path: Path) -> Path:
    """为过采样行为测试复制一份显式开启过采样的职业配置。"""
    import yaml

    source = Path("config/models/black_mage/artzip/config.yaml")
    from ccg_config.policy import load_policy_config

    payload = load_policy_config(source)
    payload["oversampling"]["enabled"] = True
    target = tmp_path / "black_mage_oversampling.yaml"
    target.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return target


def make_demo_pt(
    tmp_path: Path,
    actions: list[str],
    *,
    fight_id: str,
) -> Path:
    fight_duration = max(len(actions) * 3.5, 10.0)
    from tests.helpers import require_inprocess_backend

    require_inprocess_backend()
    skill_book = SkillBook.from_project_config(load_project_config(job_tag="black_mage"))
    with InProcessEngine("black_mage") as engine, engine.create_backend(fight_remaining=fight_duration, max_history=None) as backend:
        fight_payload = make_demo_payload(backend, skill_book, actions, fight_id=fight_id)
        # 动作生成会推进后端 history；构建训练样本前重新初始化到空历史
        backend.init(fight_remaining=fight_duration)
        payload = build_training_samples(backend, skill_book, fight_payload)
    source_path = tmp_path / "raw" / f"{fight_id}.json"
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_text("{}", encoding="utf-8", newline="\n")
    _TEST_TRAINING_PAYLOADS[source_path.resolve()] = payload
    write_test_compiled_cache(source_path, payload, tmp_path / ".cache", {})
    return source_path


def make_illegal_action_pt(tmp_path: Path) -> Path:
    from tests.helpers import (
        build_test_scene_context,
        forced_movement_window_token,
        raid_buff_window_token,
        targetable_window_token,
    )

    fight_payload = {
        "fight_id": "illegal_action_demo",
        "job_tag": "black_mage",
        "player": "Tester",
        "encounter": "Demo",
        "duration": 12.0,
        "scene_context": build_test_scene_context(
            targetable_tokens=[
                targetable_window_token(0.0, 12.0, targetable=False, segment_kind="downtime"),
            ],
            forced_movement_tokens=[
                forced_movement_window_token(0.0, 2.0),
            ],
            raid_buff_tokens=[
                raid_buff_window_token(1.0, 5.0),
            ],
        ),
        "actions": [
            {
                "time_offset": 0.0,
                "request_time_offset": 0.0,
                "time_gap": 0.0,
                "action_key": "lucid_dreaming",
                "fight_remaining": 12.0,
                "anchor": "combat",
            }
        ],
    }
    payload = _build_training_samples(fight_payload)
    source_path = tmp_path / "raw" / "illegal_action_demo.json"
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_text("{}", encoding="utf-8", newline="\n")
    _TEST_TRAINING_PAYLOADS[source_path.resolve()] = payload
    write_test_compiled_cache(source_path, payload, tmp_path / ".cache", {})
    return source_path


def make_demo_payload(
    backend,
    skill_book,
    actions: list[str],
    *,
    fight_id: str,
) -> dict[str, object]:
    from tests.helpers import (
        build_test_scene_context,
        forced_movement_window_token,
        raid_buff_window_token,
        targetable_window_token,
    )

    fight_duration = max(len(actions) * 3.5, 10.0)
    return {
        "fight_id": fight_id,
        "job_tag": "black_mage",
        "player": "Tester",
        "encounter": "Demo",
        "duration": fight_duration,
        "scene_context": build_test_scene_context(
            targetable_tokens=[
                targetable_window_token(0.0, 30.0, targetable=True, segment_kind="combat"),
            ],
            forced_movement_tokens=[
                forced_movement_window_token(1.0, 2.0),
            ],
            raid_buff_tokens=[
                raid_buff_window_token(3.0, 8.0),
            ],
        ),
        "actions": build_demo_actions(backend, skill_book, actions, fight_duration=fight_duration),
    }


def write_test_compiled_cache(
    source_path: Path,
    payload: dict[str, object],
    cache_dir: Path,
    dataset_kwargs: dict[str, object],
) -> None:

    cache_dir = Path(cache_dir)
    cache_path = cache_path_for_source(cache_dir, source_path)
    if cache_path.is_file():
        return
    reader = TrainingSourceReader(payload)
    normalizer = dataset_kwargs.get("normalizer") or Normalizer()
    normalizer.configure_job_resources(reader.job_tag)
    normalizer.register_schema(reader.schema)
    int_dtype = dataset_kwargs.get("int_dtype", torch.int32)
    float_dtype = dataset_kwargs.get("float_dtype", torch.float32)
    shard_size = int(dataset_kwargs.get("compiled_cache_shard_size", 512))
    vocab = SkillVocab.build_from_job_tag(reader.job_tag)
    history_bank = build_history_bank(
        reader,
        normalizer=normalizer,
        skill_vocab=vocab,
        skill_feature_names=reader.skill_feature_names,
        int_dtype=int_dtype,
        float_dtype=float_dtype,
    )
    builder = TrainingSampleBuilder(
        int_dtype=int_dtype,
        float_dtype=float_dtype,
        num_actions=reader.num_actions,
        history_bank=history_bank,
    )
    signature = build_cache_signature(
        source_path,
        int_dtype=int_dtype,
        float_dtype=float_dtype,
        normalizer=normalizer,
        shard_size=shard_size,
    )
    write_compiled_cache_stream(
        cache_path,
        source_path,
        source_stamp=FileInventory.snapshot([source_path]),
        signature=signature,
        config_dependencies={},
        reader=reader,
        sample_batches=(
            [builder.build(reader, index) for index in range(start, min(start + shard_size, reader.num_samples))]
            for start in range(0, reader.num_samples, shard_size)
        ),
        num_samples=reader.num_samples,
        vocab_signature=tuple(vocab),
        shard_size=shard_size,
        history_bank=history_bank,
    )


def build_demo_actions(
    backend,
    skill_book,
    actions: list[str],
    *,
    fight_duration: float,
) -> list[dict[str, object]]:
    """通过绝对时间状态机接口生成合法的测试动作序列。"""
    request_time = 0.0
    previous_time_offset: float | None = None
    payload: list[dict[str, object]] = []

    for action_key in actions:
        skill = skill_book.get(action_key)
        result = backend.submit_action(request_time, action_key)
        assert result.accepted, (
            f"unexpected illegal demo action: {action_key} / {result.reason} "
            f"at {request_time:.4f}"
        )

        time_offset = round(request_time, 4)
        time_gap = 0.0 if previous_time_offset is None else round(time_offset - previous_time_offset, 4)
        payload.append(
            {
                "time_offset": time_offset,
                "request_time_offset": time_offset,
                "time_gap": time_gap,
                "action_key": action_key,
                "fight_remaining": round(max(0.0, fight_duration - time_offset), 4),
                "anchor": "combat",
            }
        )
        previous_time_offset = time_offset
        accepted_time = result.accepted_timestamp
        assert accepted_time is not None
        action_lock_seconds = max(
            float(skill.cast_time),
            float(skill.recast_time) if skill.kind is ActionKind.GCD else 0.0,
        )
        effect_time = (
            request_time
            if result.effect_timestamp is None
            else float(result.effect_timestamp)
        )
        request_time = round(
            max(
                request_time,
                effect_time,
                float(accepted_time) + action_lock_seconds,
            ),
            4,
        )

    return payload


def make_causal_source(*, history_length=0):
    space = ActionSpace.from_job_tag("black_mage")
    keys = {
        "player_state_feature_keys": ["previous_action_after.mp", "request_state.mp", "request_state.time_seconds"],
        "buff_state_feature_keys": [],
        "target_buff_state_feature_keys": ["previous_action_after.target.current_gcd_dot_potency", "request_state.target.current_gcd_dot_potency"],
        "resource_state_feature_keys": [],
        "skill_state_feature_keys": [f"{snapshot}.{key}.{field}" for snapshot in ("previous_action_after", "request_state")
                                     for key in space.action_keys for field in SKILL_STATE_FIELDS],
    }
    token = {"player_state": [10000.0, 10000.0, 0.0], "buff_state": [], "target_buff_state": [0.0, 0.0], "resource_state": [], "skill_state": [1, 1, 0] * (2 * len(space.action_keys))}
    samples = []
    for step in range(history_length + 1):
        history = [{"skill_id": 0, "skill_key": "ogcd_wait", "kind": 0, "potency": 0.0,
                    "available_charges": 1, "max_charges": 1} for _ in range(step)]
        samples.append({
            "step": step + 1,
            "context": {
                "job_tag": "black_mage", "schema_version": CANONICAL_CONTEXT_SCHEMA_VERSION,
                "history_cursor": len(history),
                "scene_context": build_test_scene_context(), "skill_history_context": history,
                "state_history_context": {**keys, "tokens": [deepcopy(token) for _ in history],
                                          "execution_metrics": [{"cumulative_dot_potency": 0.0} for _ in history]},
                "current_state_context": {**keys, "tokens": [deepcopy(token)]},
                "action_keys": list(space.action_keys), "action_legal_mask": [True] * len(space.action_keys),
                "action_values": [1.0] * len(space.action_keys),
            },
            "label": {"action_key": "ogcd_wait", "action_index": space.action_keys.index("ogcd_wait"), "cast_time_seconds": 0.0},
        })
    return {"sample_schema_version": TRAINING_SAMPLE_SCHEMA_VERSION, "job_tag": "black_mage", "fight_id": "synthetic", "fight_scene_context": build_test_scene_context(), "samples": samples}


def make_sample_builder(reader, **kwargs):
    kwargs.setdefault("float_dtype", torch.float32)
    if "history_bank" not in kwargs:
        kwargs["history_bank"] = build_history_bank(
            reader, normalizer=None,
            skill_vocab=SkillVocab.build_from_job_tag(reader.job_tag),
            skill_feature_names=reader.skill_feature_names,
            int_dtype=torch.int32, float_dtype=kwargs["float_dtype"],
        )
    return TrainingSampleBuilder(int_dtype=torch.int32,
                                 num_actions=reader.num_actions, **kwargs)
