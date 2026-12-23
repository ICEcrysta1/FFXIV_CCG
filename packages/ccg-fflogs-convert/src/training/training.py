"""Rust 按绝对时间回放整场请求与场景事实，转换层合成场景字段和监督标签。"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict

from ccg_runtime.inprocess_backend import replay_policy_sequence
from ccg_runtime.scene_state import (
    SceneFactScheduler,
    rewrite_scene_player_state,
)

from common.context.contracts import SCENE_EPSILON
from common.policy.data.schema import TRAINING_SAMPLE_SCHEMA_VERSION

from ..config.constants import _round_time
from ..scene.scene_builders import normalize_scene_context
from ..scene.scene_queries import resolve_anchor
from .history_bank import HistoryPrefixInterner

OGCD_WAIT_ACTION_KEY = "ogcd_wait"


def build_training_samples(
    backend,
    skill_book,
    fight_payload: dict[str, object],
    *,
    policy_action_key: str = OGCD_WAIT_ACTION_KEY,
) -> dict[str, object]:
    """把一场战斗展开成逐决策样本，场景和已冻结的历史行在样本间只读共享。"""
    actions = fight_payload.get("actions", [])
    if not isinstance(actions, list) or not actions:
        raise ValueError("fight payload must contain at least one action")

    scheduler = SceneFactScheduler(normalize_scene_context(fight_payload.get("scene_context")))
    fight_duration = float(fight_payload.get("duration", 0.0))
    requests = []
    for source_step, action in enumerate(actions, 1):
        if not isinstance(action, dict):
            raise TypeError(f"action at source step {source_step} must be an object")
        cast_seconds = action.get("actual_cast_seconds")
        requests.append({
            "timestamp": float(action.get("request_time_offset", action.get("time_offset", 0.0))),
            "skill_key": str(action["action_key"]),
            "actual_cast_seconds": None if cast_seconds is None else float(cast_seconds),
        })
    initial = min(request["timestamp"] for request in requests)
    if abs(initial) > SCENE_EPSILON:
        raise ValueError(f"fight payload request timeline must start at 0, got {initial:.4f}")

    facts = _replay_facts(scheduler, fight_payload.get("external_events", []))
    frames = replay_policy_sequence(
        backend, requests, facts, fight_duration=fight_duration, policy_action_key=policy_action_key,
    )
    history = HistoryPrefixInterner()
    pending_actions: deque[str] = deque()
    history_markers: list[dict[str, object]] = []
    samples: list[dict[str, object]] = []
    resolved_sequence: list[str] = []
    for frame in frames:
        markers = frame.get("history_markers", ())
        source_index = int(frame["source_index"])
        raw_action = actions[source_index]
        timestamp = float(frame["timestamp"])
        context = rewrite_scene_player_state(frame["context"], scene_state_at=scheduler.state_at)
        history_start = history.cursor
        history.append_delta(context)
        context["scene_context"] = scheduler.scene_context
        step_index = len(samples) + 1
        action_key = policy_action_key if frame["is_wait"] else str(raw_action["action_key"])
        _validate_history_delta(
            context, pending_actions, history_start, markers, step=step_index, action_key=action_key,
        )
        history_markers.extend(markers)
        if frame["is_wait"]:
            sample = _wait_sample(context, timestamp, fight_duration, policy_action_key)
        else:
            submission = frame["submission"]
            if not submission["accepted"]:
                raise ValueError(
                    "logged action was rejected by the state machine: "
                    f"step={step_index}, action={action_key}, request_time={timestamp:.4f}, "
                    f"reason={submission['reason']}"
                )
            pending_actions.append(action_key)
            sample = _real_action_sample(
                raw_action, skill_book.get(action_key), context, timestamp, submission, fight_duration,
            )
        sample["step"] = step_index
        sample["source_step"] = source_index + 1
        samples.append(sample)
        resolved_sequence.append(action_key)
    return {
        "sample_schema_version": TRAINING_SAMPLE_SCHEMA_VERSION,
        "job_tag": str(fight_payload.get("job_tag", backend.job_tag)),
        "fight_id": str(fight_payload.get("fight_id", "unknown_fight")),
        "player": fight_payload.get("player"),
        "encounter": fight_payload.get("encounter"),
        "ranking": fight_payload.get("ranking"),
        "annotation_status": fight_payload.get("annotation_status", "unannotated"),
        "fight_scene_context": scheduler.scene_context,
        "num_samples": len(samples),
        "resolved_sequence": resolved_sequence,
        "history_markers": history_markers,
        "samples": samples,
    }


def _replay_facts(scheduler: SceneFactScheduler, external_events: object) -> list[dict[str, object]]:
    """只在转换回放层合并提交计划；死亡与复活不属于场景窗口。"""
    facts = [asdict(fact) for fact in scheduler.facts_from(0.0)]
    if not isinstance(external_events, list):
        raise TypeError("external_events must be a list")
    for event in external_events:
        if (not isinstance(event, dict) or not {"timestamp", "event_kind"} <= set(event)
                or set(event) - {"timestamp", "event_kind", "mp"}):
            raise ValueError("external player events require timestamp, event_kind and optional revival mp")
        timestamp = event["timestamp"]
        if (event["event_kind"] not in {"player_death", "player_revived", "player_revived_lb3"} or isinstance(timestamp, bool)
                or not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp) or timestamp < 0.0):
            raise ValueError("external player events require a finite, non-past timestamp")
        if "mp" in event and (event["event_kind"] != "player_revived"
                or isinstance(event["mp"], bool) or not isinstance(event["mp"], int) or event["mp"] < 0):
            raise ValueError("only revival events accept non-negative integer mp")
        facts.append({**event, "timestamp": float(timestamp)})
    return sorted(facts, key=lambda fact: fact["timestamp"])


def _real_action_sample(raw_action, skill, context, request_time, submission, fight_duration):
    action_key = str(raw_action["action_key"])
    observed_cast_seconds = raw_action.get("actual_cast_seconds")
    return {
        "time_offset": _round_time(request_time),
        "label": {
            "action_key": action_key,
            "skill_id": skill.game_id,
            "skill_name": skill.name,
            "raw_event_index": raw_action.get("raw_event_index"),
            "quality_labels": list(raw_action.get("quality_labels", [])),
            "action_index": _find_action_index(context["action_keys"], action_key),
            "cast_time_seconds": None if observed_cast_seconds is None else float(observed_cast_seconds),
            "is_legal": True,
            "invalid_reason": "",
            "time_gap": round(float(raw_action.get("time_gap", 0.0)), 4),
            "anchor": str(raw_action.get("anchor", "combat")),
            "fight_remaining": _round_time(max(0.0, fight_duration - request_time)),
            "timing_retry_count": 0,
            "request_time_clamped": 0.0,
            "cast_timing_source": str(raw_action.get("cast_timing_source", "")),
            "request_order_adjustment_seconds": _round_time(
                float(raw_action.get("request_order_adjustment_seconds", 0.0))
            ),
            # 状态机与日志的时序偏差证据：接受时刻/生效时刻都来自状态机。
            "queued": submission["queued"],
            "accepted_offset": _offset_or_zero(submission["accepted_timestamp"], request_time),
            "effect_offset": _offset_or_zero(submission["effect_timestamp"], request_time),
        },
        "context": context,
    }


def _wait_sample(context, decision_time, fight_duration, policy_action_key):
    return {
        "time_offset": _round_time(decision_time),
        "label": {
            "action_key": policy_action_key,
            "skill_id": 0,
            "skill_name": "",
            "action_index": _find_action_index(context["action_keys"], policy_action_key),
            "cast_time_seconds": 0.0,
            "is_legal": True,
            "invalid_reason": "",
            "time_gap": 0.0,
            "anchor": resolve_anchor(decision_time, context["scene_context"]),
            "fight_remaining": _round_time(max(0.0, fight_duration - decision_time)),
            "timing_retry_count": 0,
            "request_time_clamped": 0.0,
            "cast_timing_source": "",
        },
        "context": context,
    }


def _offset_or_zero(timestamp: float | None, base: float) -> float:
    """状态机给出的时刻相对请求时刻的偏移；缺失时记 0。"""
    return 0.0 if timestamp is None else _round_time(float(timestamp) - base)


def _find_action_index(action_keys: list[str], action_key: str) -> int:
    """在固定动作输出词表中取得监督索引，缺失时显式失败。"""
    try:
        return action_keys.index(action_key)
    except ValueError as exc:
        raise ValueError(f"action {action_key} is not present in action_keys") from exc


def _validate_history_delta(
    context, pending_actions: deque[str], start: int, markers, *, step: int, action_key: str,
) -> None:
    """新增技能必须按提交顺序生效。死亡只取消到该边界仍未生效的尾部。"""
    if len(context["current_state_context"]["tokens"]) != 1:
        raise AssertionError(
            f"current request state must contain exactly one token: step={step}, action={action_key}"
        )

    # 三类历史的增量长度和游标已经由 HistoryPrefixInterner 校验。
    history = context["skill_history_context"]
    for marker in (*markers, None):
        end = len(history)
        if marker is not None:
            end = marker["after_history_length"]
            if marker["token"] != "<dead/>" or marker["step"] != step or not start <= end <= len(history):
                raise AssertionError("death marker does not match the observed history boundary")
        for index in range(start, end):
            row = history[index]
            skill_id = row.get("skill_id")
            if skill_id is not None and float(skill_id) == 0.0:
                continue
            expected = pending_actions.popleft() if pending_actions else None
            if str(row["skill_key"]) != expected:
                raise AssertionError(
                    "label leak: exported skill_history_context is not a prefix of the resolved "
                    f"pre-label sequence: step={step}, action={action_key}, "
                    f"history_index={index}, expected={expected}, actual={row['skill_key']}"
                )
        if marker is not None:
            pending_actions.clear()
        start = end
