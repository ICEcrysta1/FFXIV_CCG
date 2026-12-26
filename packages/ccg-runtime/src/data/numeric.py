"""转换与在线回放共用的技能数值输入。"""

from __future__ import annotations

from collections.abc import Mapping

_NON_MODEL_FIELDS = frozenset({
    "skill_id", "skill_key", "skill_name", "invalid_reason",
    "value", "available_charges", "next_cooldown_seconds",
})


def skill_feature_row(token: Mapping[str, object], names: tuple[str, ...]) -> tuple[float, ...]:
    """按模型保存的列顺序取值，缺失的数值列补零。"""
    if "time_seconds" in token:
        raise ValueError("skill token must not include time_seconds")
    kind = token.get("kind")
    if isinstance(kind, bool) or kind not in (0, 1):
        raise ValueError(f"skill kind must be numeric 0 or 1, got {kind!r}")
    values: dict[str, float] = {}
    for key, value in token.items():
        if key not in _NON_MODEL_FIELDS:
            _flatten_numeric_mapping(value, key, values)
    return tuple(values.get(name, 0.0) for name in names)


def _flatten_numeric_mapping(value: object, prefix: str, output: dict[str, float]) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            _flatten_numeric_mapping(child, f"{prefix}.{key}", output)
    elif isinstance(value, (int, float)):
        output[prefix] = float(value)
