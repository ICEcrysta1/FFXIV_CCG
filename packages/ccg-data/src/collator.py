"""训练样本合批、历史裁剪与监督字段填充。"""

from __future__ import annotations

import random

from ccg_contracts.context_fields import (
    CONTEXT_FIELDS_BY_NAME,
    CURRENT_STATE_RAW_FIELDS,
    ENCODING_BANK_FIELDS,
    RAW_SCENE_FIELDS,
)
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.precision import load_tensor_dtypes

from .encoding.history_window import (
    fit_history_suffix_length,
    history_dead_positions,
    visible_scene_count,
)


def collate_model_inputs(samples):
    """按独立轴右侧补齐变长场景、动作和死亡事件；固定动作保持原始顺序。"""
    if not samples:
        raise ValueError("cannot collate empty model inputs")
    if any(sample.keys() != samples[0].keys() for sample in samples[1:]):
        raise ValueError("model input fields must match across rows")
    if any(value.shape[0] != 1 for sample in samples for value in sample.values() if isinstance(value, torch.Tensor)):
        raise ValueError("each input must contain exactly one row")
    if len(samples) == 1:
        return samples[0]
    result = {}
    for key in samples[0]:
        values = [sample[key] for sample in samples]
        if isinstance(values[0], torch.Tensor):
            field = CONTEXT_FIELDS_BY_NAME.get(key)
            if field is not None and field.sequence_axis is not None:
                result[key] = torch.nn.utils.rnn.pad_sequence(
                    [value[0] for value in values], batch_first=True,
                    padding_value=field.padding_value,
                )
            else:
                result[key] = torch.cat(values, dim=0)
        else:
            result[key] = [list(value[0]) for value in values]
    return result


class TrainingCollator:
    """按语义分组对 batch 做 padding。"""

    def __init__(
        self,
        *,
        history_truncation_enabled: bool = False,
        history_truncation_probability: float = 0.0,
        history_min_recent: int = 1,
        plan_packing: bool = False,
        index_dtype=None,
        rng=None,
    ):
        if not 0.0 <= history_truncation_probability <= 1.0:
            raise ValueError("history_truncation_probability must be between 0 and 1")
        if history_min_recent < 1:
            raise ValueError("history_min_recent must be >= 1")
        self.history_truncation_enabled = bool(history_truncation_enabled)
        self.history_truncation_probability = float(history_truncation_probability)
        self.history_min_recent = int(history_min_recent)
        self._plan_packing = plan_packing
        # forkserver 要序列化合批器，默认随机数模块在 worker 内取用。
        self._rng = rng
        self._index_dtype = index_dtype if index_dtype is not None else load_tensor_dtypes().index_dtype

    def __call__(self, samples: list[dict[str, object]]) -> dict[str, object]:
        if not samples:
            return {}

        windows = [self._truncate_early_history(sample) for sample in samples]
        dense = "_decisions" in windows[0]
        decisions = [decision for window in windows for decision in window["_decisions"]] if dense else windows
        action_keys = tuple(decisions[0]["action_keys"])
        if not action_keys or any(tuple(sample["action_keys"]) != action_keys for sample in decisions):
            raise ValueError("batch samples must share the same fixed action output space")
        for sample in decisions:
            if (sample["action_values"].shape != (len(action_keys),)
                    or sample["action_legal_mask"].shape != (len(action_keys),)):
                raise ValueError("action supervision width must match the fixed output action space")
            label_index = int(sample["label_index"])
            if not 0 <= label_index < len(action_keys) or str(sample["label_action_key"]) != action_keys[label_index]:
                raise ValueError("label must match the fixed output action index")

        batch = {
            "metadata": [sample["metadata"] for sample in decisions],
            "action_keys": [sample["action_keys"] for sample in windows],
            "history_action_keys": [_compact_history_action_keys(sample) for sample in windows],
            "label_action_key": [sample["label_action_key"] for sample in decisions],
            "label_index": torch.tensor(
                [sample["label_index"] for sample in decisions],
                dtype=self._index_dtype,
            ),
            "action_legal_mask": torch.stack(
                [sample["action_legal_mask"] for sample in decisions]
            ),
            "action_values": torch.stack([sample["action_values"] for sample in decisions]),
        }
        if dense:
            batch.update(_decision_layout(windows))
        elif "mtp_targets" in decisions[0]:
            batch["mtp_targets"] = torch.tensor(
                [sample["mtp_targets"] for sample in decisions], dtype=self._index_dtype,
            )
        history_lengths = [int(sample["history_length"]) for sample in windows]
        scene_lengths = [sample["scene_abs_values"].shape[0] for sample in windows]
        dead_positions = [
            history_dead_positions(sample.get("_history_markers", ()), sample["history_end"] - 1, length)
            for sample, length in zip(windows, history_lengths)
        ]
        for field in CURRENT_STATE_RAW_FIELDS:
            key = field.name
            batch[key] = torch.stack([sample[key] for sample in windows])
        bank, history_ends = _merge_history_banks(windows)
        batch["history_lengths"] = torch.tensor(history_lengths, dtype=self._index_dtype)
        batch["history_ends"] = torch.tensor(history_ends, dtype=self._index_dtype)
        for key, value in bank.items():
            batch[f"history_bank_{key}"] = value
        batch["history_mask"] = _build_length_mask(history_lengths)
        batch["history_dead_positions"] = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(positions, dtype=self._index_dtype) for positions in dead_positions],
            batch_first=True,
        )
        dead_lengths = [len(positions) for positions in dead_positions]
        batch["history_dead_mask"] = _build_length_mask(dead_lengths)
        batch["scene_mask"] = _build_length_mask(scene_lengths)
        if self._plan_packing:
            # 在随机裁短后按实际锚点重算可见数，供 CUDA 直接分配紧凑输出。
            visible = [visible_scene_count(window["_history_budget"], length)
                       for window, length in zip(windows, history_lengths, strict=True)]
            batch["_scene_width"] = max(visible)
            batch["_history_count"] = sum(history_lengths)
            batch["_death_count"] = sum(dead_lengths)
            batch["_packed_count"] = sum(visible) + 2 * batch["_history_count"] + batch["_death_count"] + len(windows)

        pad_sequence = torch.nn.utils.rnn.pad_sequence
        for field in RAW_SCENE_FIELDS:
            batch[field.name] = pad_sequence(
                [sample[field.name] for sample in windows], batch_first=True,
                padding_value=field.padding_value,
            )
        return batch

    def _truncate_early_history(self, sample: dict[str, object]) -> dict[str, object]:
        """仅截掉早期历史，保留最近状态；scene 和当前请求状态保持原样。"""
        # 只有首个待预测状态之前的历史可裁短，窗口内所有决策必须保留。
        protected = len(sample["_decisions"]) - 1 if "_decisions" in sample else 0
        history_length = int(sample["history_length"]) - protected
        rng = random if self._rng is None else self._rng
        if (
            history_length <= self.history_min_recent
            or not self.history_truncation_enabled
            or self.history_truncation_probability <= 0.0
            or rng.random() >= self.history_truncation_probability
        ):
            return sample

        keep_length = rng.randint(self.history_min_recent, history_length - 1)
        keep_length = fit_history_suffix_length(keep_length + protected, **sample["_history_budget"])
        if keep_length < protected:
            return sample
        truncated = dict(sample)
        truncated["history_length"] = keep_length
        return truncated


def _decision_layout(windows):
    """读出位置从末条状态向前按状态/动作对计数，重复惩罚只看对应决策之前的动作。"""
    rows, columns, offsets, counts, targets = [], [], [], [], []
    for row, window in enumerate(windows):
        decisions = window["_decisions"]
        count = len(decisions)
        counts.append(count)
        rows.extend([row] * count)
        columns.extend(range(count))
        offsets.extend(range(2 * (count - 1), -1, -2))
        if "mtp_targets" in window:
            tail = window["mtp_targets"]
            labels = [d["label_index"] for d in decisions] + tail
            targets.extend(labels[i:i + len(tail)] for i in range(1, count + 1))
    result = {
        "decision_counts": counts,
        "decision_rows": torch.tensor(rows, dtype=torch.long),
        "decision_columns": torch.tensor(columns, dtype=torch.long),
        "decision_offsets": torch.tensor(offsets, dtype=torch.long),
        "_decision_width": max(counts),
    }
    if targets:
        result["mtp_targets"] = torch.tensor(targets, dtype=torch.long)
    return result


def _build_length_mask(lengths: list[int]):
    """一次广播生成整个 batch 的右侧 padding mask，支持全空序列。"""
    return torch.arange(max(lengths)).unsqueeze(0) < torch.tensor(lengths).unsqueeze(1)


def _merge_history_banks(samples: list[dict[str, object]]):
    """按显式 source bank ID 合并；同 source 即使样本被复制也只合并一次。"""
    groups: dict[object, int] = {}
    ordered: list[dict[str, object]] = []
    sample_offsets: list[int] = []
    total_rows = 0
    bank_keys = tuple(field.name for field in ENCODING_BANK_FIELDS)
    for sample in samples:
        bank_id = sample["history_bank_id"]
        offset = groups.get(bank_id)
        if offset is None:
            bank = {key: sample[f"history_bank_{key}"] for key in bank_keys}
            offset = total_rows
            groups[bank_id] = offset
            ordered.append(bank)
            total_rows += bank["skill_ids"].shape[0]
        sample_offsets.append(offset)

    if len(ordered) == 1:
        merged = ordered[0]
    else:
        merged = {
            field.name: torch.cat([bank[field.name] for bank in ordered], dim=field.sequence_axis)
            for field in ENCODING_BANK_FIELDS
        }
    history_ends = [
        int(sample["history_end"]) + offset
        for sample, offset in zip(samples, sample_offsets)
    ]
    return merged, history_ends


def _compact_history_action_keys(sample: dict[str, object]) -> list[str]:
    bank_keys = sample["history_bank_action_keys"]
    end = int(sample["history_end"])
    length = int(sample["history_length"])
    return [str(key) for key in bank_keys[end - length : end]]
