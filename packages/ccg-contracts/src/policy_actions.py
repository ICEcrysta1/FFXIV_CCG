"""模型策略控制动作配置。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ccg_config.yaml import reject_unknown_keys

OGCD_WAIT_ACTION_KEY = "ogcd_wait"


@dataclass(frozen=True)
class PolicyActionDefinition:
    """不进入游戏技能表、但会进入模型动作空间与词表的控制动作。"""

    key: str
    raw_id: int
    name: str
    kind: str
    behavior: str
    value: float
    tags: tuple[str, ...]


def parse_policy_actions(payload: Mapping[str, object]) -> tuple[PolicyActionDefinition, ...]:
    """校验项目配置中的策略控制动作，保留词表依赖的声明顺序。"""
    raw_actions = payload.get("policy_actions")
    if not isinstance(raw_actions, Mapping):
        raise TypeError("policy action config must define a policy_actions mapping")

    actions: list[PolicyActionDefinition] = []
    raw_ids: set[int] = set()
    fields = PolicyActionDefinition.__dataclass_fields__.keys() - {"key"}
    for raw_key, raw_definition in raw_actions.items():
        key = str(raw_key).strip()
        if not key:
            raise ValueError("policy action key must not be empty")
        reject_unknown_keys(raw_definition, fields, section=f"policy action {key}")

        raw_id = _require_int(raw_definition, "raw_id", action_key=key)
        if raw_id in raw_ids:
            raise ValueError(f"duplicate policy action raw_id: {raw_id}")
        raw_ids.add(raw_id)

        kind = _require_text(raw_definition, "kind", action_key=key)
        if kind not in {"gcd", "ogcd"}:
            raise ValueError(
                f"unsupported policy action kind for {key}: {kind}"
            )

        raw_tags = raw_definition.get("tags", ())
        if not isinstance(raw_tags, Sequence) or isinstance(raw_tags, (str, bytes)):
            raise TypeError(f"policy action {key}.tags must be a sequence")

        actions.append(
            PolicyActionDefinition(
                key=key,
                raw_id=raw_id,
                name=_require_text(raw_definition, "name", action_key=key),
                kind=kind,
                behavior=_require_text(raw_definition, "behavior", action_key=key),
                value=float(raw_definition.get("value", 1.0)),
                tags=tuple(str(tag) for tag in raw_tags),
            )
        )
    return tuple(actions)


def _require_text(
    definition: Mapping[object, object],
    field: str,
    *,
    action_key: str,
) -> str:
    value = definition.get(field)
    text = str(value).strip() if value is not None else ""
    if not text:
        raise ValueError(f"policy action {action_key}.{field} must not be empty")
    return text


def _require_int(
    definition: Mapping[object, object],
    field: str,
    *,
    action_key: str,
) -> int:
    value = definition.get(field)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"policy action {action_key}.{field} must be an integer")
    return value
