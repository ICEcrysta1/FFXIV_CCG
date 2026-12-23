"""Rust 与 Python 共用的场景窗口常量与字段模板。"""

from __future__ import annotations

from ccg_config.project import load_schema_config

_schema = load_schema_config()
_contracts = _schema["contracts"]
_scene_context_keys = _contracts["scene_context_keys"]

TARGETABLE_WINDOW_CONTEXT_KEY = str(_scene_context_keys["targetable"])
FORCED_MOVEMENT_CONTEXT_KEY = str(_scene_context_keys["forced_movement"])
RAID_BUFF_WINDOW_CONTEXT_KEY = str(_scene_context_keys["raid_buff"])
TARGET_COUNT_WINDOW_CONTEXT_KEY = str(_scene_context_keys["target_count"])
SCENE_CONTEXT_ABSOLUTE_MODE = str(_contracts["scene_context_absolute_mode"])
SLIDECAST_WINDOW_SECONDS = float(_contracts["slidecast_window_seconds"])
SCENE_EPSILON = float(_contracts["scene_epsilon"])

_scene = _schema["scene_context"]
_window_extra_fields = _scene["window_extra_fields"]
WINDOW_TIME_FIELDS = tuple(_scene["window_time_fields"])
TARGETABLE_SEGMENT_KINDS = tuple(_scene["targetable_segment_kinds"])
RAID_BUFF_WINDOW_SOURCE_KEYS = tuple(_scene["raid_buff_window_source_keys"])


def _window_feature_keys(
    extra_fields: tuple[str, ...],
    *,
    source_keys: tuple[str, ...] | None = None,
) -> tuple[str, ...]:
    """按窗口的时间字段 + 额外字段模板构造 feature keys。

    YAML 模板中的 `{key}` 占位由 source_keys 逐个展开（团辅窗口）。
    """
    expanded: list[str] = []
    for field in extra_fields:
        if "{key}" in field:
            for source_key in (source_keys or ()):
                expanded.append(field.format(key=source_key))
        else:
            expanded.append(field)
    return (*WINDOW_TIME_FIELDS, *expanded)


def raid_buff_window_feature_keys(source_keys: tuple[str, ...]) -> tuple[str, ...]:
    """按配置中的团辅标记技能构造 scene token feature keys。"""
    if not source_keys:
        raise ValueError("raid buff window source keys must not be empty")
    return _window_feature_keys(
        tuple(_window_extra_fields["raid_buff"]),
        source_keys=source_keys,
    )


TARGETABLE_WINDOW_FEATURE_KEYS = _window_feature_keys(
    (
        *tuple(_window_extra_fields["targetable"]),
        *(f"segment_kind.{kind}" for kind in TARGETABLE_SEGMENT_KINDS),
    )
)

FORCED_MOVEMENT_FEATURE_KEYS = _window_feature_keys(
    tuple(_window_extra_fields["forced_movement"])
)

RAID_BUFF_WINDOW_FEATURE_KEYS = raid_buff_window_feature_keys(RAID_BUFF_WINDOW_SOURCE_KEYS)

TARGET_COUNT_WINDOW_FEATURE_KEYS = _window_feature_keys(
    tuple(_window_extra_fields["target_count"])
)
