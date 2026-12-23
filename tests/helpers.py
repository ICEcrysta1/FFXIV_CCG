"""测试共用辅助函数。"""

from __future__ import annotations

from ccg_fflogs_convert.scene import scene_builders

from common.context.scene import (
    FORCED_MOVEMENT_CONTEXT_KEY,
    RAID_BUFF_WINDOW_CONTEXT_KEY,
    TARGET_COUNT_WINDOW_CONTEXT_KEY,
    TARGETABLE_WINDOW_CONTEXT_KEY,
    build_empty_scene_context,
)

DEFAULT_BASE_GCD = 2.5
forced_movement_window_token = scene_builders.build_forced_movement_window_token
raid_buff_window_token = scene_builders.build_raid_buff_window_token
targetable_window_token = scene_builders.build_targetable_window_token


def build_test_scene_context(
    *,
    targetable_tokens: list[list[float]] | None = None,
    forced_movement_tokens: list[list[float]] | None = None,
    raid_buff_tokens: list[list[float]] | None = None,
    target_count_tokens: list[list[float]] | None = None,
) -> dict[str, object]:
    scene_context = build_empty_scene_context()
    if targetable_tokens is not None:
        scene_context[TARGETABLE_WINDOW_CONTEXT_KEY]["tokens"] = targetable_tokens
    if forced_movement_tokens is not None:
        scene_context[FORCED_MOVEMENT_CONTEXT_KEY]["tokens"] = forced_movement_tokens
    if raid_buff_tokens is not None:
        scene_context[RAID_BUFF_WINDOW_CONTEXT_KEY]["tokens"] = raid_buff_tokens
    if target_count_tokens is not None:
        scene_context[TARGET_COUNT_WINDOW_CONTEXT_KEY]["tokens"] = target_count_tokens
    return scene_context


def build_test_history_context(length: int) -> dict[str, object]:
    return {
        "skill_history_context": [
            {"skill_key": f"skill_{index}", "kind": index % 2, "potency": 100.0 + index}
            for index in range(length)
        ],
        "state_history_context": {
            "tokens": [
                {group: [float(index + offset) for offset in range(136)]
                 for group in ("player_state", "self_status", "enemy_status", "cooldowns")}
                for index in range(length)
            ],
            "execution_metrics": [
                {"cumulative_dot_potency": float(index * 60), "executed_gcd_count": index + 1}
                for index in range(length)
            ],
        },
        "current_state_context": {"tokens": [{"player_state": [float(length)]}]},
    }


def history_vector_value(history_payload, group_key: str, feature_key: str, *, token_index: int = 0) -> float:
    index = history_payload[f"{group_key}_feature_keys"].index(feature_key)
    return history_payload["tokens"][token_index][group_key][index]


def require_inprocess_backend() -> None:
    import pytest
    from ccg_runtime.inprocess_backend import _load_native_module

    try:
        _load_native_module()
    except RuntimeError as exc:
        if isinstance(exc.__cause__, ImportError):
            pytest.skip("Rust 状态机原生扩展未构建；请先执行 ./setup.sh")
        raise
