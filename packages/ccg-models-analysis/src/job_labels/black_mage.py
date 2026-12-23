"""黑魔模型分析专用的职业状态标签。"""

from __future__ import annotations

import numpy as np


def decision_state_labels(batch, layout) -> tuple[np.ndarray, np.ndarray]:
    """从整批当前绝对状态读取 AF/UI 和 MP。"""
    values = batch["current_state_abs_values"]
    if not {"resource_state", "player_state"} <= layout.group_slices.keys():
        return np.full(len(values), "unknown"), np.full(len(values), np.nan)
    indices = {key: index for index, key in enumerate(layout.base_feature_keys)}
    missing = batch["current_state_null_mask"]

    def column(key):
        index = indices.get(key)
        if index is None:
            return np.full(len(values), np.nan)
        return values[:, index].float().masked_fill(missing[:, index], float("nan")).numpy()

    fire = column("request_state.astral_fire")
    ice = column("request_state.umbral_ice")
    mp = column("request_state.mp")
    mp[~np.isfinite(mp) | (mp < 0)] = np.nan
    states = np.array([
        f"AF{round(af)}" if af >= 0.5 else f"UI{round(ui)}" if ui >= 0.5 else "neutral"
        for af, ui in zip(fire, ice, strict=True)
    ])
    return states, mp
