"""训练样本合批、历史裁剪与监督字段填充。"""

from __future__ import annotations

import random
from collections.abc import Mapping

from ccg_contracts.context_fields import (
    CURRENT_STATE_RAW_FIELDS,
    ENCODING_BANK_FIELDS,
    RAW_SCENE_FIELDS,
)
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.precision import load_tensor_dtypes

from .encoding.history_window import fit_history_suffix_length, visible_scene_count


class TrainingCollator:
    """按语义分组对 batch 做 padding。"""

    def __init__(
        self,
        *,
        history_truncation_enabled: bool = False,
        history_truncation_probability: float = 0.0,
        history_min_recent: int = 1,
        require_quality_percentile: bool = False,
        plan_packing: bool = False,
        int_dtype=None,
        index_dtype=None,
        float_dtype=None,
        rng=None,
    ):
        if not 0.0 <= history_truncation_probability <= 1.0:
            raise ValueError("history_truncation_probability must be between 0 and 1")
        if history_min_recent < 1:
            raise ValueError("history_min_recent must be >= 1")
        self.history_truncation_enabled = bool(history_truncation_enabled)
        self.history_truncation_probability = float(history_truncation_probability)
        self.history_min_recent = int(history_min_recent)
        self._require_quality_percentile = bool(require_quality_percentile)
        self._plan_packing = plan_packing
        # forkserver 要序列化合批器，默认随机数模块在 worker 内取用。
        self._rng = rng
        precision = load_tensor_dtypes() if (int_dtype is None or index_dtype is None or float_dtype is None) else None
        self._int_dtype = int_dtype if int_dtype is not None else precision.int_dtype
        self._index_dtype = index_dtype if index_dtype is not None else precision.index_dtype
        self._float_dtype = float_dtype if float_dtype is not None else precision.float_dtype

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
            if sample["action_values"].shape != (len(action_keys),) or sample["action_legal_mask"].shape != (len(action_keys),):
                raise ValueError("action supervision width must match the fixed output action space")
            label_index = int(sample["label_index"])
            if not 0 <= label_index < len(action_keys) or str(sample["label_action_key"]) != action_keys[label_index]:
                raise ValueError("label must match the fixed output action index")

        quality_supervision = _collate_quality_supervision(
            decisions, int_dtype=self._int_dtype, float_dtype=self._float_dtype,
        )

        batch = {
            "metadata": [sample["metadata"] for sample in decisions],
            "action_keys": [sample["action_keys"] for sample in windows],
            "history_action_keys": [_compact_history_action_keys(sample) for sample in windows],
            "label_action_key": [sample["label_action_key"] for sample in decisions],
            **quality_supervision,
            "label_index": torch.tensor(
                [sample["label_index"] for sample in decisions],
                dtype=self._index_dtype,
            ),
            "action_legal_mask": torch.stack(
                [sample["action_legal_mask"] for sample in decisions]
            ),
            "action_values": torch.stack([sample["action_values"] for sample in decisions]),
        }
        if "mtp_targets" in decisions[0]:
            batch["mtp_targets"] = torch.tensor(
                [sample["mtp_targets"] for sample in decisions], dtype=self._index_dtype,
            )
        _validate_quality_supervision(
            batch, require_percentile=self._require_quality_percentile,
        )
        if dense:
            batch.update(_decision_layout(windows))
        history_lengths = [int(sample["history_length"]) for sample in windows]
        scene_lengths = [sample["scene_abs_values"].shape[0] for sample in windows]
        dead_positions = [_history_dead_positions(sample) for sample in windows]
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


def _collate_quality_supervision(
    samples: list[dict[str, object]], *, int_dtype, float_dtype,
) -> dict[str, object]:
    """统一组装可变长质量标签、标注可用性和来源排名。"""
    empty = torch.empty(0, dtype=int_dtype)
    quality_levels = [sample.get("quality_label_levels", empty) for sample in samples]
    quality_lengths = [int(levels.numel()) for levels in quality_levels]
    # 稀疏标签只复制有值的行，避免为每个未标注决策创建空张量视图。
    padded_quality_levels = torch.zeros((len(samples), max(quality_lengths)), dtype=int_dtype)
    for index, (levels, length) in enumerate(zip(quality_levels, quality_lengths, strict=True)):
        if length or levels.ndim != 1:
            padded_quality_levels[index, :length] = levels.squeeze(tuple(range(levels.ndim - 1))).expand(length)
    quality_label_mask = _build_length_mask(quality_lengths)
    quality_statuses = [sample["metadata"].get("quality_label_status", "unannotated") for sample in samples]
    return {
        "quality_label_levels": padded_quality_levels,
        "quality_label_mask": quality_label_mask,
        "quality_annotation_available": torch.tensor(
            [status in {"attributed_label", "no_attributed_label"} for status in quality_statuses],
            dtype=torch.bool,
        ),
        "source_quality": torch.tensor(
            [
                -1.0 if sample["metadata"].get("percentile") is None
                else float(sample["metadata"]["percentile"]) / 100.0
                for sample in samples
            ],
            dtype=float_dtype,
        ),
    }


def _validate_quality_supervision(
    batch: Mapping[str, object], *, require_percentile: bool,
) -> None:
    """在 CPU 数据入口校验静态监督字段，损失计算不再读取设备标量。"""
    levels = batch["quality_label_levels"]
    mask = batch["quality_label_mask"]
    available = batch["quality_annotation_available"]
    quality = batch["source_quality"]
    if any(value.device.type != "cpu" for value in (levels, mask, available, quality)):
        raise ValueError("quality supervision must be collated on CPU")
    if bool((mask & ((levels < 1) | (levels > 3))).any()):
        raise ValueError("quality label levels must be 1, 2 or 3")
    tagged = mask.any(dim=1)
    if bool((tagged & ~available).any()):
        raise ValueError("attributed quality labels require available annotation")
    # 精确排名只用于质量加权；验证或关闭质量损失时允许旧数据缺少排名。
    if not require_percentile:
        return
    bad_quality = tagged & (
        ~torch.isfinite(quality) | (quality < 0.0) | (quality > 1.0)
    )
    if bool(bad_quality.any()):
        raise ValueError("attributed quality labels require a percentile within [0, 100]")


def _build_length_mask(lengths: list[int]):
    """一次广播生成整个 batch 的右侧 padding mask，支持全空序列。"""
    return torch.arange(max(lengths)).unsqueeze(0) < torch.tensor(lengths).unsqueeze(1)


def _merge_history_banks(samples: list[dict[str, object]]):
    """按显式 source bank ID 合并；同 source 即使样本被复制也只合并一次。"""
    groups: dict[str, int] = {}
    ordered: list[dict[str, object]] = []
    sample_offsets: list[int] = []
    total_rows = 0
    bank_keys = tuple(field.name for field in ENCODING_BANK_FIELDS)
    for sample in samples:
        bank = {key: sample[f"history_bank_{key}"] for key in bank_keys}
        bank_id = sample.get("history_bank_id")
        if bank_id is None or not str(bank_id):
            raise ValueError("compact history sample is missing history_bank_id")
        offset = groups.get(str(bank_id))
        if offset is None:
            offset = total_rows
            groups[str(bank_id)] = offset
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


def _history_dead_positions(sample: dict[str, object]) -> list[int]:
    """窗口首尾边界均保留；随机裁短后依据最终动作窗口重新定位。"""
    end = int(sample["history_end"]) - 1
    start = end - int(sample["history_length"])
    return [
        int(marker["after_history_length"]) - start
        for marker in sample.get("_history_markers", ())
        if start <= int(marker["after_history_length"]) <= end
    ]
