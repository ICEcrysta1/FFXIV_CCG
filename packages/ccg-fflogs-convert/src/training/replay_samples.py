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
    fight_id = str(fight_payload.get("fight_id", "unknown_fight"))
    plan = _plan_requests(backend, requests, facts, actions, fight_duration, fight_id)
    frames = replay_policy_sequence(backend, [request for _, request in plan], facts)
    history = HistoryPrefixInterner()
    history_markers: list[dict[str, object]] = []
    samples: list[dict[str, object]] = []
    resolved_sequence: list[str] = []
    for (source_index, request), frame in zip(plan, frames, strict=True):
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
        label = {
            "action_key": action_key,
            "action_index": _find_action_index(context["action_keys"], action_key),
            "fight_remaining": max(0.0, fight_duration - timestamp),
            "is_legal": True,
        }
        if action_key == OGCD_WAIT_ACTION_KEY:
            label.update(
                cast_time_seconds=0.0, cast_timing_source="", time_gap=0.0,
                anchor=resolve_anchor(timestamp, scheduler.scene_context),
            )
        else:
            submission = frame["submission"]
            _require_accepted(submission, request, source_index)
            raw = actions[source_index]
            label.update(
                raw_event_index=raw.get("raw_event_index"),
                cast_time_seconds=request["actual_cast_seconds"],
                cast_timing_source=str(raw.get("cast_timing_source", "")),
                time_gap=float(raw.get("time_gap", 0.0)),
                anchor=str(raw.get("anchor", "combat")),
                request_order_adjustment_seconds=float(raw.get("request_order_adjustment_seconds", 0.0)),
                queued=submission["queued"],
                accepted_offset=submission["accepted_timestamp"] - request["timestamp"],
                effect_offset=submission["effect_timestamp"] - request["timestamp"],
            )
        samples.append({
            "step": step_index,
            "source_step": source_index + 1,
            "time_offset": timestamp,
            "request_time_offset": request["timestamp"],
            "label": label,
            "context": context,
        })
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


def _plan_requests(backend, requests, facts, actions, duration, fight_id):
    """先按真实效果顺序对齐排队动作，再统计整场插入间隔。"""
    windows = replay_policy_sequence(backend, requests, facts, windows_only=True)
    for index in range(1, len(requests)):
        previous = windows[index - 1]["submission"]
        if not previous["accepted"]:
            break
        if not previous["queued"]:
            continue
        current = windows[index]["submission"]
        at = requests[index]["timestamp"]
        effect = previous["effect_timestamp"]
        earlier = actions[index - 1].get("time_offset")
        later = actions[index].get("time_offset")
        # 同刻预排的效果也可能先于队列接受。只在日志已确认上一动作生效时对齐。
        if (current["accepted"] and at < effect and current["effect_timestamp"] <= effect
                and earlier is not None and later is not None and earlier <= at and earlier <= later):
            original = requests[index - 1]
            requests[index - 1] = dict(original, confirmed_by=at)
            aligned = replay_policy_sequence(backend, requests, facts, windows_only=True)
            if aligned[-1]["submission"]["accepted"] or (
                not windows[-1]["submission"]["accepted"] and len(aligned) >= len(windows)
            ):
                windows = aligned
            else:
                requests[index - 1] = original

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


def _find_action_index(action_keys: list[str], action_key: str) -> int:
    """在固定动作输出词表中取得监督索引，缺失时显式失败。"""
    try:
        return action_keys.index(action_key)
    except ValueError as exc:
        raise ValueError(f"action {action_key} is not present in action_keys") from exc
