"""从指定源码树采集非状态 token 基线；独立进程运行，不启动模型或训练。"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path


def capture_cases():
    """只用两个小型固定轨迹，经过真实桥接、raw bank 和正式 live 编码器。"""
    import torch
    from ccg_config.game import SkillBook
    from ccg_config.policy import ModelConfig
    from ccg_config.project import load_project_config
    from ccg_fflogs_convert.scene.scene_builders import (
        build_target_count_window_token as target_count_window_token,
    )
    from ccg_fflogs_convert.source.source_reader import TrainingSourceReader
    from ccg_fflogs_convert.training.history_bank import build_history_bank
    from ccg_fflogs_convert.training.training import build_training_samples
    from ccg_models_replay.context import (
        LiveBatchBuilder,
        SceneTemplateProvider,
    )
    from ccg_runtime.engine.backend import InProcessEngine

    from common.policy.data import Normalizer, SkillVocab
    from tests.helpers import (
        build_test_scene_context,
        forced_movement_window_token,
        raid_buff_window_token,
        targetable_window_token,
    )

    torch.set_num_threads(1)
    normalizer = Normalizer()
    normalizer.ensure_job_resources("black_mage")
    vocabulary = SkillVocab.build_from_job_tag("black_mage")
    skills = SkillBook.from_project_config(load_project_config(job_tag="black_mage"))
    scenes = {
        "empty_scene": build_test_scene_context(),
        "all_window_types": build_test_scene_context(
            targetable_tokens=[
                targetable_window_token(0, 30, targetable=True, segment_kind="combat"),
                targetable_window_token(30, 40, targetable=False, segment_kind="downtime"),
                targetable_window_token(40, 100, targetable=True, segment_kind="combat_final"),
            ],
            forced_movement_tokens=[
                forced_movement_window_token(60.004, 65.007),
                forced_movement_window_token(64.002, 67.006),
            ],
            raid_buff_tokens=[raid_buff_window_token(0, 8), raid_buff_window_token(50.004, 55.007)],
            target_count_tokens=[target_count_window_token(0, 2, 2), target_count_window_token(70.004, 80.006, 3)],
        ),
    }
    results = {}
    with InProcessEngine("black_mage", capacity=1) as engine:
        for name, scene in scenes.items():
            with engine.create_backend(max_history=None) as backend:
                payload = build_training_samples(backend, skills, {
                    "fight_id": name, "job_tag": "black_mage", "duration": 100.0,
                    "scene_context": scene,
                    "actions": [
                        {"time_offset": time, "request_time_offset": time, "time_gap": 6.0,
                         "action_key": key, "anchor": "combat"}
                        for time, key in [(0.0, "fire_iii"), (6.0, "high_thunder"),
                                          (12.0, "blizzard_iii"), (18.0, "fire_iii"), (24.0, "lucid_dreaming")]
                    ],
                })
                reader = TrainingSourceReader(payload)
                normalizer.register_schema(reader.schema)
                bank = build_history_bank(
                    reader, torch=torch, normalizer=normalizer, skill_vocab=vocabulary,
                    skill_feature_names=reader.skill_feature_names,
                    int_dtype=torch.int32, float_dtype=torch.float32,
                )
                scene_values, scene_types = reader.scene_tokens(0, float_dtype=torch.float32, int_dtype=torch.int32)
                provider = SceneTemplateProvider.from_reader(reader, enabled=bool(len(scene_values)))
                builder = LiveBatchBuilder(
                    backend=backend, vocab=vocabulary, normalizer=normalizer, schema=reader.schema,
                    skill_feature_names=reader.skill_feature_names, scene_provider=provider,
                    device=torch.device("cpu"), max_history=5,
                    model_config=ModelConfig(context_capacity=len(scene_values) + 2 * 5 + 1, history_reset_keep=2),
                    action_keys=reader.action_keys, action_is_gcd=reader.action_is_gcd,
                )
                encoded = []
                for sample in payload["samples"]:
                    for limit in (0, 2, 5):
                        batch, _ = builder.build_from_canonical(sample["context"], gcd_phase=True, max_history=limit)
                        encoded.append({"step": sample["step"], "max_history": limit, "inputs": {
                            field: _tensor_payload(batch[field]) for field in (
                                "history_skill_ids", "history_skill_features", "history_mask",
                                "scene_vectors", "scene_types", "scene_mask",
                            )
                        }})
                results[name] = {
                    "canonical": [{
                        "step": sample["step"], "history_cursor": sample["context"]["history_cursor"],
                        "skill_history_context": sample["context"]["skill_history_context"],
                        "scene_context": sample["context"]["scene_context"],
                        "label_action_key": sample["label"]["action_key"],
                        "label_action_index": sample["label"]["action_index"],
                    } for sample in payload["samples"]],
                    "raw": {
                        **{field: _tensor_payload(bank[field]) for field in (
                            "skill_ids", "skill_features", "skill_potencies", "cumulative_dot_potencies",
                        )},
                        "bank_action_keys": list(bank["action_keys"]),
                        "action_keys": list(reader.action_keys),
                        "action_to_vocab_id": list(reader.action_to_vocab_id),
                        "action_is_gcd": list(reader.action_is_gcd),
                        "scene_abs_values": _tensor_payload(scene_values),
                        "scene_types": _tensor_payload(scene_types),
                    },
                    "model": encoded,
                }
    return results


def _tensor_payload(value):
    return {"dtype": str(value.dtype), "shape": list(value.shape), "values": value.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--origin-commit", required=True)
    args = parser.parse_args()
    repo, output = args.repo_root.resolve(), args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refuse to overwrite frozen baseline: {output}")
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    from ccg_runtime.data.json_io import JSON_BROTLI_SUFFIX, atomic_write_json

    if not output.name.lower().endswith(JSON_BROTLI_SUFFIX):
        parser.error(f"baseline output must end with {JSON_BROTLI_SUFFIX}")
    source_paths = (
        "packages/ccg-fight-engine/src/outputs/tokens.rs",
        "packages/ccg-fflogs-convert/src/training/training.py",
        "packages/ccg-models-replay/src/context.py",
        "common/policy/data/encoding/context_encoding.py",
        "common/policy/data/encoding/normalizer.py",
    )
    artifact = {
        "origin_commit": args.origin_commit,
        "source_sha256": {name: hashlib.sha256((repo / name).read_bytes()).hexdigest() for name in source_paths},
        "description": "真实技能与 policy wait；空场景和四类窗口；非二进制端点；空历史和裁剪窗口；CPU FP32，无训练",
        "cases": capture_cases(),
    }
    atomic_write_json(output, artifact)


def test_non_state_tokens_match_frozen_pre_refactor_baseline():
    """保留旧基线，迁移技能状态两列后继续逐项验收其余非状态输入。"""
    from copy import deepcopy

    import torch
    from ccg_runtime.data.json_io import read_json

    from tests.helpers import require_inprocess_backend

    require_inprocess_backend()
    baseline_path = Path(__file__).with_name("state_refactor_non_state_baseline.json.br")
    baseline = read_json(baseline_path)
    assert len(baseline["origin_commit"]) == 40
    assert len(baseline["source_sha256"]) == 5
    actual = capture_cases()
    expected = deepcopy(baseline["cases"])

    def check_scaled_values(current, saved, *, scene_types=None):
        assert current["dtype"] == saved["dtype"]
        values = torch.tensor(saved["values"], dtype=torch.float32).reshape(saved["shape"])
        if scene_types is None:
            # 旧 18 列中的 available_charges/next_cooldown_seconds 已移入状态。
            values = values[..., [index for index in range(values.shape[-1]) if index not in (1, 16)]]
            saved["shape"] = list(values.shape)
            # 固定技能字段按名称排序，末列为 potency；旧基线技能的充能上限均为 1。
            values[..., -1] = (values[..., -1] * (2500 / 2000)).clamp(max=1)
        else:
            # 三个时间列从 /120 改为 /270；target_count 类型的第四列从 /3 改为 /5。
            values[..., :3] *= 120 / 270
            types = torch.tensor(scene_types["values"], dtype=torch.long).reshape(scene_types["shape"])
            values[..., 3] = torch.where(types == 3, values[..., 3] * (3 / 5), values[..., 3])
        assert current["shape"] == saved["shape"]
        new_values = torch.tensor(current["values"], dtype=torch.float32).reshape(current["shape"])
        torch.testing.assert_close(new_values, values, rtol=1e-6, atol=1e-7)
        # 浮点重新除法允许末位舍入差异，其余结构与原始记录仍逐项精确比较。
        saved["values"] = current["values"]

    for name, saved_case in expected.items():
        current_case = actual[name]
        check_scaled_values(current_case["raw"]["skill_features"], saved_case["raw"]["skill_features"])
        assert len(current_case["model"]) == len(saved_case["model"])
        for current_batch, saved_batch in zip(current_case["model"], saved_case["model"], strict=True):
            current_inputs, saved_inputs = current_batch["inputs"], saved_batch["inputs"]
            # 旧基线保留了失效场景的空行；只移除这些行，其余有效值继续逐项对照。
            mask_payload = saved_inputs["scene_mask"]
            visible_columns = torch.tensor(mask_payload["values"], dtype=torch.bool).reshape(mask_payload["shape"]).any(dim=0)
            for key in ("scene_vectors", "scene_types", "scene_mask"):
                field = saved_inputs[key]
                values = torch.tensor(field["values"]).reshape(field["shape"])[:, visible_columns]
                field["shape"], field["values"] = list(values.shape), values.tolist()
            check_scaled_values(current_inputs["history_skill_features"], saved_inputs["history_skill_features"])
            check_scaled_values(current_inputs["scene_vectors"], saved_inputs["scene_vectors"],
                                scene_types=saved_inputs["scene_types"])
    assert actual == expected


if __name__ == "__main__":
    main()
