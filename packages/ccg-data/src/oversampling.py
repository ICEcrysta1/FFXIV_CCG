"""职业级动作序列过采样规则。

规则匹配以一个 raw source 的完整 label 时间线为单位：忽略动作不参与动作模式比较，
但位于命中首尾动作之间的全部样本都会获得该规则权重。
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from ccg_contracts.oversampling import (
    ActionPattern,
    OversamplingConfig,
    OversamplingRule,
)

_CAST_TIME_EPSILON = 1e-6


@dataclass(frozen=True)
class _ActionEvent:
    """单个训练 label 对应的动作事件。"""

    sample_offset: int
    action_key: str
    cast_time_seconds: object


class SequenceOversampler:
    """把命中的完整动作区间转换为样本权重。"""

    def __init__(self, config: OversamplingConfig):
        self._ignored_actions = frozenset(config.ignored_actions)
        self._rules = tuple(
            sorted(
                config.rules,
                key=lambda rule: (
                    len(rule.sequence),
                    sum(pattern.cast_mode is not None for pattern in rule.sequence),
                ),
                reverse=True,
            )
        )

    def build_source_weights(
        self,
        samples: Sequence[dict[str, object]],
    ) -> tuple[int, ...]:
        """为单一 raw source 的连续样本生成权重。

        忽略动作会从模式匹配序列中移除，但命中区间内的忽略动作仍保留权重，
        以便被重复的 batch 仍能复现完整上下文。
        """
        events = tuple(
            _build_action_event(
                sample,
                sample_offset=sample_offset,
            )
            for sample_offset, sample in enumerate(samples)
        )
        return self.build_source_weights_from_events(events, sample_count=len(samples))

    def build_source_weights_from_events(
        self,
        events: Iterable[_ActionEvent],
        *,
        sample_count: int,
    ) -> tuple[int, ...]:
        """从事件流构建权重，只保留最长规则所需的匹配窗口。"""
        if sample_count < 0:
            raise ValueError("sample_count must be >= 0")
        weights = [1] * sample_count
        if not sample_count or not self._rules:
            return tuple(weights)

        max_sequence_length = max(len(rule.sequence) for rule in self._rules)
        matched_events: list[_ActionEvent] = []
        for event in events:
            if event.action_key in self._ignored_actions:
                continue
            matched_events.append(event)
            if len(matched_events) > max_sequence_length:
                del matched_events[0]

            rule = self._match_ending_at(matched_events, len(matched_events) - 1)
            if rule is None:
                continue
            start_index = len(matched_events) - len(rule.sequence)
            start_offset = matched_events[start_index].sample_offset
            end_offset = event.sample_offset
            for sample_offset in range(start_offset, end_offset + 1):
                weights[sample_offset] = max(weights[sample_offset], rule.weight)
        return tuple(weights)

    def _match_ending_at(
        self,
        events: Sequence[_ActionEvent],
        end_index: int,
    ) -> OversamplingRule | None:
        for rule in self._rules:
            if len(rule.sequence) > end_index + 1:
                continue
            start_index = end_index - len(rule.sequence) + 1
            if all(
                _event_matches_pattern(event, pattern)
                for event, pattern in zip(
                    events[start_index : end_index + 1],
                    rule.sequence,
                    strict=True,
                )
            ):
                return rule
        return None


def build_sample_weights(dataset, oversampler: SequenceOversampler | None) -> tuple[int, ...] | None:
    """按 raw source 识别命中区间，并把完整序列映射成训练样本权重。"""
    if oversampler is None:
        return None

    weights = [1] * len(dataset)
    for source_indices in dataset.iter_source_index_ranges():
        events = (
            _build_action_event(
                dataset[index],
                sample_offset=sample_offset,
            )
            for sample_offset, index in enumerate(source_indices)
        )
        source_weights = oversampler.build_source_weights_from_events(
            events,
            sample_count=len(source_indices),
        )
        for dataset_index, weight in zip(source_indices, source_weights, strict=True):
            if weight < 1:
                raise ValueError(
                    f"oversampling sample weight must be >= 1: index={dataset_index}, weight={weight}"
                )
            weights[dataset_index] = weight
    return tuple(weights)


def _build_action_event(
    sample: dict[str, object],
    *,
    sample_offset: int,
) -> _ActionEvent:
    return _ActionEvent(
        sample_offset=sample_offset,
        action_key=str(sample.get("label_action_key", "")),
        cast_time_seconds=sample.get("label_cast_time_seconds"),
    )


def _event_matches_pattern(event: _ActionEvent, pattern: ActionPattern) -> bool:
    if event.action_key != pattern.action_key:
        return False
    if pattern.cast_mode is None:
        return True
    return _cast_time_is_mode(event.cast_time_seconds, pattern.cast_mode)


def _cast_time_is_mode(cast_time: object, mode: int) -> bool:
    """按实际读条秒数判断瞬发 `(0)` 或读条 `(1)`。"""
    if cast_time is None:
        return False
    is_instant = float(cast_time) <= _CAST_TIME_EPSILON
    return is_instant if mode == 0 else not is_instant
