"""职业模型中的动作序列过采样配置。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from ccg_config.project import parse_strict_bool

_ACTION_SUFFIX_PATTERN = re.compile(r"^(?P<action>.+?)\s*\((?P<mode>[01])\)$")
_DEFAULT_IGNORED_ACTIONS = frozenset({"ogcd_wait"})


@dataclass(frozen=True)
class ActionPattern:
    """一项规则动作及其可选的实际读条约束。"""

    action_key: str
    cast_mode: int | None = None


@dataclass(frozen=True)
class OversamplingRule:
    """一条完整动作序列的过采样规则。"""

    sequence: tuple[ActionPattern, ...]
    weight: int


@dataclass(frozen=True)
class OversamplingConfig:
    ignored_actions: tuple[str, ...]
    rules: tuple[OversamplingRule, ...]


def parse_oversampling_config(oversampling: object, *, config_path: Path) -> OversamplingConfig | None:
    if oversampling is None:
        return None
    if not isinstance(oversampling, dict):
        raise TypeError(f"oversampling must be a mapping: {config_path}")
    if not parse_strict_bool(oversampling.get("enabled", True), field_name="oversampling.enabled"):
        return None
    ignored_actions_raw = oversampling.get("ignored_actions", ()) or ()
    if not isinstance(ignored_actions_raw, (list, tuple)):
        raise TypeError(f"oversampling ignored_actions must be a list: {config_path}")
    ignored_actions = _DEFAULT_IGNORED_ACTIONS.union(
        str(action).strip()
        for action in ignored_actions_raw
        if str(action).strip()
    )

    rules: list[OversamplingRule] = []
    seen_sequences: set[tuple[ActionPattern, ...]] = set()
    for raw_rule in oversampling.get("rules", []):
        if not isinstance(raw_rule, dict):
            raise TypeError(f"oversampling rules must be mappings: {config_path}")
        sequence = tuple(
            _parse_action_pattern(action, config_path=config_path)
            for action in raw_rule.get("sequence", ())
        )
        if not sequence:
            raise ValueError(f"oversampling rule sequence must not be empty: {config_path}")
        if sequence in seen_sequences:
            raise ValueError(f"duplicate oversampling rule sequence: {sequence!r}")
        seen_sequences.add(sequence)
        weight = int(raw_rule.get("weight", 1))
        if weight < 1:
            raise ValueError(f"oversampling rule weight must be >= 1: {config_path}")
        rules.append(OversamplingRule(sequence=sequence, weight=weight))

    if not rules:
        return None
    return OversamplingConfig(ignored_actions=tuple(sorted(ignored_actions)), rules=tuple(rules))


def _parse_action_pattern(value: object, *, config_path: Path) -> ActionPattern:
    """解析 `技能`、`技能(0)` 和 `技能(1)` 三种规则动作写法。"""
    text = str(value).strip()
    if not text:
        raise ValueError(f"oversampling action pattern must not be empty: {config_path}")

    match = _ACTION_SUFFIX_PATTERN.fullmatch(text)
    if match is not None:
        action = match.group("action").strip()
        if not action:
            raise ValueError(f"oversampling action pattern must include an action: {config_path}")
        return ActionPattern(action_key=action, cast_mode=int(match.group("mode")))

    if "(" in text or ")" in text:
        raise ValueError(
            f"oversampling action cast mode must be '(0)' or '(1)': {text!r} ({config_path})"
        )
    return ActionPattern(action_key=text)
