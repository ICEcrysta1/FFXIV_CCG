"""Rust 按绝对时间回放整场请求与场景事实，转换层合成场景字段和监督标签。"""

from __future__ import annotations

from dataclasses import asdict
from math import isfinite
from random import Random
from statistics import fmean, pstdev

from ccg_config.versions import TRAINING_SAMPLE_SCHEMA_VERSION
from ccg_contracts.policy_actions import OGCD_WAIT_ACTION_KEY
from ccg_contracts.scene import SCENE_EPSILON
from ccg_runtime.engine.backend import replay_policy_sequence
from ccg_runtime.scene.state import (
    SceneFactScheduler,
    rewrite_scene_player_state,
)

from ..scene.builders import normalize_scene_context
from ..scene.queries import resolve_anchor
from .history_bank import HistoryPrefixInterner


def build_training_samples(
    backend,
    skill_book,
    fight_payload: dict[str, object],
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
    if not isfinite(fight_duration):
        raise ValueError("fight duration must be finite")
    windows = replay_policy_sequence(backend, requests, facts, windows_only=True)
    fight_id = str(fight_payload.get("fight_id", "unknown_fight"))
    plan = _plan_requests(requests, windows, fight_duration, fight_id)
    frames = replay_policy_sequence(backend, [request for _, request in plan], facts)
    history = HistoryPrefixInterner()
    history_markers: list[dict[str, object]] = []
    samples: list[dict[str, object]] = []
    resolved_sequence: list[str] = []
    for (source_index, request), frame in zip(plan, frames, strict=True):
        raw_action = actions[source_index]
        timestamp = float(frame["timestamp"])
        context = rewrite_scene_player_state(frame["context"], scene_state_at=scheduler.state_at)
        history.append_delta(context)
        context["scene_context"] = scheduler.scene_context
        step_index = len(samples) + 1
        action_key = request["skill_key"]
        # 一个请求最多贡献一行，历史不能包含本次或未来的标签。
        if history.cursor > len(samples):
            raise AssertionError(f"label leak: history exceeds prior decisions at step={step_index}")
        history_markers.extend(dict(marker, step=step_index) for marker in frame.get("history_markers", ()))
        if action_key == OGCD_WAIT_ACTION_KEY:
            sample = _wait_sample(context, timestamp, fight_duration)
        else:
            submission = frame["submission"]
            _require_accepted(submission, request, source_index)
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
        "fight_id": fight_id,
        "player": fight_payload.get("player"),
        "encounter": fight_payload.get("encounter"),
        "ranking": fight_payload.get("ranking"),
        "base_gcd": fight_payload.get("gcd_time"),
        "fight_scene_context": scheduler.scene_context,
        "num_samples": len(samples),
        "resolved_sequence": resolved_sequence,
        "history_markers": history_markers,
        "samples": samples,
    }


def _require_accepted(submission, request, index):
    if not submission["accepted"]:
        raise ValueError(
            "logged action was rejected by the state machine: "
            f"step={index + 1}, action={request['skill_key']}, request_time={request['timestamp']:.4f}, "
            f"reason={submission['reason']}"
        )


def _after_instant_gcd(window):
    return window["previous"] == "gcd" and window["cast_seconds"] == 0


def _plan_requests(requests, windows, duration, fight_id):
    """先收齐真实插入，再在各窗口末次插入之后补一次等待。"""
    last_weave = {}
    delays = []
    for index, (request, row) in enumerate(zip(requests, windows, strict=True)):
        _require_accepted(row["submission"], request, index)
        if not row["weave"]:
            continue
        window = row["window"]
        gcd = row["gcd_index"]
        if gcd not in last_weave and window and _after_instant_gcd(window):
            delay = request["timestamp"] - window["opened_at"]
            if delay > 0:
                delays.append(delay)
        last_weave[gcd] = index

    # 每场独立采样，进程数、调度顺序和其他战斗不影响结果。
    rng = Random(fight_id)
    mean, sigma = (fmean(delays), pstdev(delays)) if delays else (None, 0.0)
    plan = []
    for index, (request, row) in enumerate(zip(requests, windows, strict=True)):
        window = row["window"]
        if not window or index <= last_weave.get(row["gcd_index"], -1):
            plan.append((index, request))
            continue
        end = window["weave_deadline"]
        if end is not None:
            delay = window["delay"]
            if mean is not None and _after_instant_gcd(window):
                delay = rng.gauss(mean, sigma)
                while delay <= 0:
                    delay = rng.gauss(mean, sigma)
            at = window["opened_at"] + delay
            if at < min(end, duration) and at <= request["timestamp"]:
                plan.append((index, {"timestamp": at, "skill_key": OGCD_WAIT_ACTION_KEY}))
        at = row["gcd_observation"]
        if at is not None and at < duration:
            request = dict(request, observe_at=at)
        plan.append((index, request))
    return plan


def _replay_facts(scheduler: SceneFactScheduler, external_events: object) -> list[dict[str, object]]:
    """只在转换回放层合并提交计划；死亡与复活不属于场景窗口。"""
    facts = [asdict(fact) for fact in scheduler.facts_from(0.0)]
    if not isinstance(external_events, list):
        raise TypeError("external_events must be a list")
    facts.extend(external_events)
    return sorted(facts, key=lambda fact: fact["timestamp"])


def _real_action_sample(raw_action, skill, context, decision_time, submission, fight_duration):
    request_time = float(raw_action.get("request_time_offset", raw_action.get("time_offset", 0.0)))
    action_key = str(raw_action["action_key"])
    observed_cast_seconds = raw_action.get("actual_cast_seconds")
    return {
        "time_offset": decision_time,
        "request_time_offset": request_time,
        "label": {
            "action_key": action_key,
            "skill_id": skill.game_id,
            "skill_name": skill.name,
            "raw_event_index": raw_action.get("raw_event_index"),
            "action_index": _find_action_index(context["action_keys"], action_key),
            "cast_time_seconds": None if observed_cast_seconds is None else float(observed_cast_seconds),
            "is_legal": True,
            "invalid_reason": "",
            "time_gap": float(raw_action.get("time_gap", 0.0)),
            "anchor": str(raw_action.get("anchor", "combat")),
            "fight_remaining": max(0.0, fight_duration - decision_time),
            "timing_retry_count": 0,
            "request_time_clamped": 0.0,
            "cast_timing_source": str(raw_action.get("cast_timing_source", "")),
            "request_order_adjustment_seconds": float(raw_action.get("request_order_adjustment_seconds", 0.0)),
            # 状态机与日志的时序偏差证据：接受时刻/生效时刻都来自状态机。
            "queued": submission["queued"],
            "accepted_offset": _offset_or_zero(submission["accepted_timestamp"], request_time),
            "effect_offset": _offset_or_zero(submission["effect_timestamp"], request_time),
        },
        "context": context,
    }


def _wait_sample(context, decision_time, fight_duration):
    return {
        "time_offset": decision_time,
        "label": {
            "action_key": OGCD_WAIT_ACTION_KEY,
            "skill_id": 0,
            "skill_name": "",
            "action_index": _find_action_index(context["action_keys"], OGCD_WAIT_ACTION_KEY),
            "cast_time_seconds": 0.0,
            "is_legal": True,
            "invalid_reason": "",
            "time_gap": 0.0,
            "anchor": resolve_anchor(decision_time, context["scene_context"]),
            "fight_remaining": max(0.0, fight_duration - decision_time),
            "timing_retry_count": 0,
            "request_time_clamped": 0.0,
            "cast_timing_source": "",
        },
        "context": context,
    }


def _offset_or_zero(timestamp: float | None, base: float) -> float:
    """状态机给出的时刻相对请求时刻的偏移；缺失时记 0。"""
    return 0.0 if timestamp is None else float(timestamp) - base


def _find_action_index(action_keys: list[str], action_key: str) -> int:
    """在固定动作输出词表中取得监督索引，缺失时显式失败。"""
    try:
        return action_keys.index(action_key)
    except ValueError as exc:
        raise ValueError(f"action {action_key} is not present in action_keys") from exc
