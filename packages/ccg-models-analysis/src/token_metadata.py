"""按决策提取模型分析所需的动作和职业状态。"""

from __future__ import annotations

import numpy as np

from .job_labels.black_mage import decision_state_labels

ANALYSIS_MP_MAX = 10000.0

# 仅用于分析显示，不写回模型的 role_ids。
ROLE_CURRENT_STATE = 4
ANALYSIS_FEATURES = {
    "step_index": "step index",
    "label_index": "label action index",
    "prediction_index": "predicted action index",
    "potency": "label skill base potency",
    "gcd_type": "label skill GCD / oGCD",
    "elemental_state": "AF/UI",
    "mp_bucket": "MP",
    "label_rank": "label rank",
    "model_logit": "model logit",
}


def build_decision_metadata(
    batch: dict[str, object],
    *,
    layout,
    job_tag: str,
    action_potencies: tuple[float, ...],
    action_is_gcd: tuple[bool, ...],
    logits: np.ndarray,
) -> dict[str, np.ndarray]:
    """每个样本只有一个决策，直接从 CPU 原始批次读取标签和绝对状态。"""
    labels = batch["label_index"].numpy()
    scores = logits[np.arange(len(labels)), labels]
    if job_tag == "black_mage":
        states, mp = decision_state_labels(batch, layout)
    else:
        states = np.full(len(labels), "unknown")
        mp = np.full(len(labels), np.nan)
    return {
        "step_index": np.array([item.get("step", np.nan) for item in batch["metadata"]], dtype=float),
        "label_index": labels,
        "prediction_index": logits.argmax(axis=1),
        "potency": np.asarray(action_potencies)[labels],
        "gcd_type": np.where(np.asarray(action_is_gcd)[labels], "GCD", "oGCD"),
        "elemental_state": states,
        "mp_bucket": mp,
        "label_rank": 1 + np.count_nonzero(logits > scores[:, None], axis=1),
        "model_logit": scores,
    }
