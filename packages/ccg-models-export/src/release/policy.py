"""ONNX 正式发布的场景与动作预算校验。"""

from __future__ import annotations

from ccg_models_export.config import (
    RELEASE_EMPTY_ACTION_BUDGET_RESERVE,
    RELEASE_EMPTY_ACTIONS_PER_GCD_BUDGET,
    RELEASE_EMPTY_MIN_GCDS,
    RELEASE_SCENE_MIN_ACTIONS,
    minimum_empty_action_budget,
)


def validate_release_scenario_request(
    *,
    scene_mode: str,
    max_steps: int,
    max_gcds: int | None,
) -> str:
    """在昂贵回放前后共用同一套正式门禁场景阈值。"""
    resolved_steps = int(max_steps)
    resolved_gcds = int(max_gcds or 0)
    if scene_mode == "empty" and resolved_gcds >= RELEASE_EMPTY_MIN_GCDS:
        required_steps = minimum_empty_action_budget(resolved_gcds)
        if resolved_steps < required_steps:
            raise ValueError(
                "formal empty-scene parity action budget is too small: "
                f"max_steps={resolved_steps}, required >= {required_steps} for "
                f"max_gcds={resolved_gcds} "
                f"({RELEASE_EMPTY_ACTIONS_PER_GCD_BUDGET} actions/GCD + "
                f"{RELEASE_EMPTY_ACTION_BUDGET_RESERVE} reserve)"
            )
        return "empty_128_gcd"
    if scene_mode == "cache" and resolved_steps >= RELEASE_SCENE_MIN_ACTIONS:
        # 保留既有证据键，避免仅因展示术语修正而让已发布报告失效。
        return "scene_100_decisions"
    raise ValueError(
        "formal release parity requires empty scene with max_gcds >= "
        f"{RELEASE_EMPTY_MIN_GCDS}, or cache scene with max_steps >= "
        f"{RELEASE_SCENE_MIN_ACTIONS} executed actions"
    )
