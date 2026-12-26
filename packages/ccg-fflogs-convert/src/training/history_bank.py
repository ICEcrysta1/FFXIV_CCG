"""从逐帧增量恢复样本历史，为训练缓存构建历史 bank。"""

from __future__ import annotations

from ccg_kernels.normalization.state import raw_history_delta

from ..source.skill_features import (
    build_skill_feature_matrix,
    extract_execution_metric,
)


class HistoryPrefixInterner:
    """每帧保留独立的前缀列表，跨帧复用只读历史行。"""

    def __init__(self):
        self._prefixes: tuple[list, list, list] = ([], [], [])

    @property
    def cursor(self) -> int:
        return len(self._prefixes[0])

    def append_delta(self, context: dict[str, object]) -> None:
        """只接收完整历史会话的连续增量，不重新比较已经冻结的旧行。"""
        start = context.get("history_start")
        end = context.get("history_cursor")
        if (
            isinstance(start, bool) or not isinstance(start, int) or start != self.cursor
            or isinstance(end, bool) or not isinstance(end, int) or end < start
        ):
            raise ValueError("incremental history cursor does not match the collected prefix")
        state_context = context.get("state_history_context")
        if not isinstance(state_context, dict):
            raise TypeError("state_history_context must be a mapping")
        deltas = (
            context.get("skill_history_context"),
            state_context.get("tokens"),
            state_context.get("execution_metrics"),
        )
        if any(not isinstance(rows, list) or len(rows) != end - start for rows in deltas):
            raise ValueError("incremental skill/state/execution_metrics history length mismatch")
        if any(not isinstance(row, dict) for rows in deltas for row in rows):
            raise ValueError("incremental history rows must contain mappings")
        # 每步仅复制前缀引用；数值对象只来自新增行，旧快照列表不受后续追加影响。
        for previous, current in zip(self._prefixes, deltas, strict=True):
            current[:0] = previous
        self._prefixes = deltas
        del context["history_start"]


def build_history_bank(
    reader,
    *,
    normalizer,
    skill_vocab,
    int_dtype,
) -> dict[str, object]:
    """一次性编码一个 source 的历史行，供样本通过 end/length 引用。

    bank 的第 0 行是 padding sentinel，后续行按状态机实际生效历史追加。
    排队动作可能让相邻样本共享同一历史长度，也可能在两次观测间结算多行；
    每个样本只保存实际历史长度对应的 end-exclusive 下标。
    """
    from ccg_kernels.pytorch.backend import torch

    skill_rows, state, execution_metrics = reader.history_rows()
    skill_ids = [0]
    action_keys = [""]
    skill_potencies = [0.0]
    cumulative_dot_potencies = [0.0]

    for index, (skill, metric) in enumerate(zip(skill_rows, execution_metrics, strict=True)):
        context = f"history bank row={index} fight={reader.fight_id}"
        skill_ids.append(skill_vocab.require_lookup(skill.get("skill_id"), context=context))
        action_keys.append(str(skill.get("skill_key", "")))
        skill_potencies.append(float(skill.get("potency", 0.0)))
        cumulative_dot_potencies.append(
            extract_execution_metric(metric, feature_name="cumulative_dot_potency", context=context)
        )

    # 技能输入在原料和归一化阶段都保持 FP32，避免低精度提前合并数值。
    feature_matrix = build_skill_feature_matrix(
        skill_rows,
        feature_names=reader.skill_feature_names,
        dtype=torch.float32,
    )
    if normalizer is not None:
        feature_matrix = normalizer.normalize_skill_features(
            feature_matrix,
            reader.skill_feature_names,
        )
    delta, reset = raw_history_delta(state.base_values, state.base_null_mask)

    def with_padding(rows):
        return torch.cat((rows.new_zeros((1, rows.shape[1])), rows))

    return {
        "skill_ids": torch.tensor(skill_ids, dtype=int_dtype),
        "skill_features": with_padding(feature_matrix),
        "state_abs_values": with_padding(state.base_values),
        "state_delta_values": with_padding(delta),
        "state_null_mask": with_padding(state.base_null_mask),
        "state_delta_reset_mask": with_padding(reset),
        "state_skill_state": with_padding(state.skill_state),
        "action_keys": tuple(action_keys),
        "skill_potencies": torch.tensor(skill_potencies, dtype=torch.float32),
        "cumulative_dot_potencies": torch.tensor(cumulative_dot_potencies, dtype=torch.float32),
    }
