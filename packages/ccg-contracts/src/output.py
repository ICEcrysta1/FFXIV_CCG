"""引擎桥接版本、规范输出字段与状态向量分组，字段顺序由 `config/schema.yaml` 定义。"""

from __future__ import annotations

from dataclasses import dataclass

from ccg_config.project import load_schema_config

_schema = load_schema_config()
_output = _schema["canonical_output"]

SIDECAR_CONTRACT_VERSION = int(_schema["contracts"]["sidecar_contract_version"])

CANONICAL_CONTEXT_SCHEMA_VERSION = int(_output["schema_version"])

CANONICAL_CONTEXT_TOP_LEVEL_KEYS = tuple(_output["top_level_keys"])

SCENE_CONTEXT_KEY = CANONICAL_CONTEXT_TOP_LEVEL_KEYS[2]
SKILL_HISTORY_CONTEXT_KEY = CANONICAL_CONTEXT_TOP_LEVEL_KEYS[3]
STATE_HISTORY_CONTEXT_KEY = CANONICAL_CONTEXT_TOP_LEVEL_KEYS[4]
CURRENT_STATE_CONTEXT_KEY = CANONICAL_CONTEXT_TOP_LEVEL_KEYS[5]
ACTION_KEYS_KEY = CANONICAL_CONTEXT_TOP_LEVEL_KEYS[6]
ACTION_LEGAL_MASK_KEY = CANONICAL_CONTEXT_TOP_LEVEL_KEYS[7]
ACTION_VALUES_KEY = CANONICAL_CONTEXT_TOP_LEVEL_KEYS[8]
STATE_CONTEXT_TOKEN_KEY = str(_output["token_key"])
STATE_SNAPSHOTS = tuple(str(value) for value in _output["state_snapshots"])
SKILL_STATE_FIELDS = tuple(str(value) for value in _schema["state_vector_fields"]["skill_state"])


@dataclass(frozen=True)
class StateVectorGroupSchema:
    """状态向量分组 schema。"""

    group_key: str
    feature_keys_field: str
    context_key: str | None
    encoding: str

    def __post_init__(self) -> None:
        if self.encoding not in {"anchored_delta", "absolute_numeric"}:
            raise ValueError(f"unknown state group encoding: {self.encoding!r}")


STATE_VECTOR_GROUP_SCHEMAS = tuple(
    StateVectorGroupSchema(
        group_key=str(group_key),
        feature_keys_field=str(spec["feature_keys_field"]),
        context_key=None if spec["context_key"] is None else str(spec["context_key"]),
        encoding=str(spec["encoding"]),
    )
    for group_key, spec in _output["state_vector_groups"].items()
)


def extract_state_feature_keys(state_context: dict[str, object]) -> dict[str, list[str]]:
    """提取状态上下文里每个向量分组的 feature key。"""
    return {
        group_schema.group_key: list(state_context[group_schema.feature_keys_field])
        for group_schema in STATE_VECTOR_GROUP_SCHEMAS
    }


def build_output_context_schema_metadata(output_context: dict[str, object]) -> dict[str, object]:
    """构造 canonical 输出的正式 schema 元数据。"""
    history_state_context = _expect_dict(output_context, STATE_HISTORY_CONTEXT_KEY)
    current_state_context = _expect_dict(output_context, CURRENT_STATE_CONTEXT_KEY)
    return {
        "schema_version": int(output_context["schema_version"]),
        "top_level_keys": list(CANONICAL_CONTEXT_TOP_LEVEL_KEYS),
        "scene_context_key": SCENE_CONTEXT_KEY,
        "skill_history_context_key": SKILL_HISTORY_CONTEXT_KEY,
        "state_history_context_key": STATE_HISTORY_CONTEXT_KEY,
        "current_state_context_key": CURRENT_STATE_CONTEXT_KEY,
        "action_keys_key": ACTION_KEYS_KEY,
        "action_legal_mask_key": ACTION_LEGAL_MASK_KEY,
        "action_values_key": ACTION_VALUES_KEY,
        "state_context_token_key": STATE_CONTEXT_TOKEN_KEY,
        "state_vector_group_keys": [
            group_schema.group_key
            for group_schema in STATE_VECTOR_GROUP_SCHEMAS
        ],
        "state_vector_feature_key_fields": {
            group_schema.group_key: group_schema.feature_keys_field
            for group_schema in STATE_VECTOR_GROUP_SCHEMAS
        },
        "state_history_feature_keys": extract_state_feature_keys(history_state_context),
        "current_state_feature_keys": extract_state_feature_keys(current_state_context),
    }


def _expect_dict(container: dict[str, object], key: str) -> dict[str, object]:
    value = container[key]
    if not isinstance(value, dict):
        raise TypeError(f"{key} must be a dict, got {type(value).__name__}")
    return value
