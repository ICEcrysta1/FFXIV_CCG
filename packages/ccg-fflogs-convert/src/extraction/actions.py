"""从 FFLogs 事件识别动作、还原请求时刻并估算 GCD。"""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterator
from itertools import chain, pairwise

from ccg_contracts.game import ActionKind
from ccg_contracts.scene import SCENE_EPSILON, SLIDECAST_WINDOW_SECONDS
from ccg_fflogs_convert.config import GcdDetectionConfig
from ccg_runtime.scene.state import merge_intervals

POTION_BUFF_ID = 1000049
POTION_SKILL_ID = 99999

# 开怪预读的 begincast 会被战斗窗口裁掉：实测首个 cast 落在开怪后 0~800ms。
# 落在该窗口内且缺少 begincast 的硬读条按技能表读条时长回拨请求时刻；
# 其余缺少 begincast 的硬读条一律按瞬发化（三连/迅速）处理。
_PREPULL_WINDOW_SECONDS = 1.5


def get_ability_id(event: dict[str, object]) -> int:
    """统一提取 FFLogs 事件里的技能 ID。"""
    if "abilityGameID" in event:
        return int(event["abilityGameID"])
    ability = event.get("ability", {})
    return int(ability.get("guid", 0)) if isinstance(ability, dict) else 0


def extract_supported_actions(
    report_payload: dict[str, object],
    source_id: int,
    skill_book,
    *,
    actual_base_gcd: float,
    skill_table_base_gcd: float,
    action_queue_window_seconds: float,
) -> tuple[list[dict[str, object]], Counter[tuple[int, str]]]:
    """从原始事件中提取技能表可识别的动作，并解析每个动作的请求时刻与读条时长。

    FFLogs 的 ``cast`` 时刻是服务器结算时刻。完整硬读条直接以配对的
    ``begincast`` 作为请求时刻；缺少 ``begincast`` 的战斗中动作按瞬发处理。
    只有开怪首个硬读条需要按技能表推断被战斗窗口裁掉的预读请求。
    """
    events = report_payload.get("events", [])
    actions, ignored_skill_counts = _collect_actions(events, source_id, skill_book)
    if not actions:
        return actions, ignored_skill_counts

    actions.sort(key=lambda action: action["timestamp"])
    _resolve_request_timing(
        actions,
        _collect_begincasts(events, source_id),
        actual_base_gcd=actual_base_gcd,
        skill_table_base_gcd=skill_table_base_gcd,
        prepull_cutoff=_prepull_cutoff(
            report_payload, actions, skill_book, actual_base_gcd=actual_base_gcd,
            skill_table_base_gcd=skill_table_base_gcd,
            action_queue_window_seconds=action_queue_window_seconds,
        ),
        begincast_match_tolerance_seconds=action_queue_window_seconds,
    )
    _stabilize_request_order(
        actions,
        action_queue_window_seconds=action_queue_window_seconds,
    )
    return actions, ignored_skill_counts


def _iter_begincasts(events: list[object], source_id: int) -> Iterator[tuple[float, int, float]]:
    for event in events:
        if isinstance(event, dict) and event.get("type") == "begincast" and event.get("sourceID") == source_id:
            yield float(event["timestamp"]) / 1000.0, get_ability_id(event), float(event.get("duration") or 0) / 1000.0


def extract_gcd_cast_windows(
    events: list[dict[str, object]],
    actions: list[dict[str, object]],
    *,
    source_id: int,
    skill_book,
) -> list[tuple[float, float]]:
    """保留含滑步的实际 GCD 读条和开怪预读。取消时刻未知时以下次起读为上界。"""
    prepulls = (
        (float(action["request_timestamp"]), int(action["skill_id"]), float(action["actual_cast_seconds"]))
        for action in actions if action.get("cast_timing_source") == "prepull_estimated"
    )
    windows = sorted(
        (start, start + duration)
        for start, skill_id, duration in chain(_iter_begincasts(events, source_id), prepulls)
        if skill_id in skill_book and skill_book.get(skill_id).kind == ActionKind.GCD
        and math.isfinite(start) and math.isfinite(duration) and duration > 0.0
    )
    return [
        (start, min(end, windows[index+1][0]) if index+1 < len(windows) else end)
        for index, (start, end) in enumerate(windows)
        if index+1 == len(windows) or windows[index+1][0] > start
    ]


def _prepull_cutoff(
    report_payload: dict[str, object], actions: list[dict[str, object]], skill_book, *,
    actual_base_gcd: float, skill_table_base_gcd: float, action_queue_window_seconds: float,
) -> float:
    """只有下一发 GCD 明显来不及在瞬发后转好时，才延长预读检测范围。"""
    fights = report_payload.get("fights", [])
    if not isinstance(fights, list) or not fights or not isinstance(fights[0], dict):
        return math.inf
    start_time = fights[0].get("start_time")
    if not isinstance(start_time, (int, float)):
        return math.inf
    fight_start = float(start_time) / 1000.0
    cutoff = fight_start + _PREPULL_WINDOW_SECONDS
    first = actions[0]
    first_effect = float(first["timestamp"])
    if first_effect <= cutoff or skill_book.get(first["skill_id"]).kind != ActionKind.GCD:
        return cutoff
    cast_seconds = _scale_nominal_cast(
        float(first["cast_time"]), actual_base_gcd=actual_base_gcd,
        skill_table_base_gcd=skill_table_base_gcd,
    )
    if first_effect - cast_seconds + SLIDECAST_WINDOW_SECONDS >= fight_start - SCENE_EPSILON:
        return cutoff
    next_gcd = next((
        action for action in actions[1:] if skill_book.get(action["skill_id"]).kind == ActionKind.GCD
    ), None)
    if next_gcd is not None:
        gap = float(next_gcd["timestamp"]) - first_effect
        if 0 < gap < actual_base_gcd - action_queue_window_seconds:
            return first_effect
    return cutoff


def _collect_actions(
    events: list[object],
    source_id: int,
    skill_book,
) -> tuple[list[dict[str, object]], Counter[tuple[int, str]]]:
    """把支持的 cast/buff 事件翻译成动作条目；``timestamp`` 为服务器结算时刻。"""
    actions: list[dict[str, object]] = []
    ignored_skill_counts: Counter[tuple[int, str]] = Counter()

    # 药效可能晚于下一个技能。用同包的物品施放定位操作，日志只剩药效时沿用药效时间。
    casts = {
        (event["packetID"], get_ability_id(event)): index
        for index, event in enumerate(events)
        if isinstance(event, dict) and event.get("sourceID") == source_id
        and event.get("type") == "cast" and event.get("packetID") is not None
    }
    potion_indices = {
        casts.get((event.get("packetID"), event.get("extraAbilityGameID")), index)
        for index, event in enumerate(events)
        if isinstance(event, dict) and event.get("sourceID") == source_id
        and event.get("type") == "applybuff" and get_ability_id(event) == POTION_BUFF_ID
    }

    for raw_event_index, event in enumerate(events):
        if not isinstance(event, dict):
            continue
        if event.get("sourceID") != source_id:
            continue

        is_potion = raw_event_index in potion_indices
        if not is_potion and event.get("type") != "cast":
            continue
        ability = event.get("ability")
        raw_name = str(ability.get("name", "?")) if isinstance(ability, dict) else "?"
        if not is_potion and (raw_name in {"攻击", "Attack"} or event.get("melee")):
            continue
        ability_id = POTION_SKILL_ID if is_potion else get_ability_id(event)
        if ability_id not in skill_book:
            if not is_potion:
                ignored_skill_counts[(ability_id, raw_name)] += 1
            continue
        skill = skill_book.get(ability_id)
        if not skill.enabled:
            continue

        actions.append(
            {
                "raw_event_index": raw_event_index,
                "timestamp": float(event["timestamp"]) / 1000.0,
                "action_key": skill.key,
                "skill_id": skill.game_id,
                "skill_name": skill.name,
                "cast_time": float(skill.cast_time),
                "is_damaging": bool(skill.potency > 0 or skill.dot_potency > 0),
            }
        )

    return actions, ignored_skill_counts


def _collect_begincasts(
    events: list[object],
    source_id: int,
) -> dict[int, list[tuple[float, float, float]]]:
    """按技能保存起读时间、读条时长和下次改读其他技能的时刻。"""
    # 倒序记录改读边界，每个技能从列表末尾按时间正序消费。
    begincasts = defaultdict(list)
    next_skill, next_start = None, math.inf
    for start, skill_id, duration in sorted(_iter_begincasts(events, source_id), reverse=True):
        if skill_id != next_skill:
            changed_at = next_start
        begincasts[skill_id].append((start, duration, changed_at))
        next_skill, next_start = skill_id, start
    return begincasts


def _resolve_request_timing(
    actions: list[dict[str, object]],
    begincasts: dict[int, list[tuple[float, float, float]]],
    *,
    actual_base_gcd: float,
    skill_table_base_gcd: float,
    prepull_cutoff: float,
    begincast_match_tolerance_seconds: float,
) -> None:
    """请求优先用真实起读。只有开怪预读按实测 GCD 和滑步窗口反推请求。"""
    for index, action in enumerate(actions):
        skill_id = int(action["skill_id"])
        effect_timestamp = float(action["timestamp"])
        paired = _take_begincast(
            begincasts.get(skill_id),
            effect_timestamp=effect_timestamp,
            match_tolerance_seconds=begincast_match_tolerance_seconds,
        )
        if paired is not None:
            request_timestamp, cast_seconds = paired
            source = "begincast_duration"
        else:
            nominal_cast = float(action["cast_time"])
            if nominal_cast > SCENE_EPSILON and index == 0 and effect_timestamp <= prepull_cutoff:
                cast_seconds = _scale_nominal_cast(
                    nominal_cast,
                    actual_base_gcd=actual_base_gcd,
                    skill_table_base_gcd=skill_table_base_gcd,
                )
                source = "prepull_estimated"
            else:
                cast_seconds = 0.0
                source = "instant_skill" if nominal_cast <= SCENE_EPSILON else "instant_cast_inferred"
            request_timestamp = effect_timestamp - max(0.0, cast_seconds - SLIDECAST_WINDOW_SECONDS)

        action["actual_cast_seconds"] = cast_seconds
        action["request_timestamp"] = request_timestamp
        action["cast_timing_source"] = source


def _take_begincast(
    entries: list[tuple[float, float, float]] | None,
    *,
    effect_timestamp: float,
    match_tolerance_seconds: float,
) -> tuple[float, float] | None:
    """只匹配时间闭合且未被改读打断的最后一次起读，允许队列窗口内的日志抖动。"""
    matched = None
    tolerance = match_tolerance_seconds + SCENE_EPSILON
    while entries and entries[-1][0] <= effect_timestamp + SCENE_EPSILON:
        start, duration, changed_at = entries.pop()
        expected_effect = start + max(0.0, duration - SLIDECAST_WINDOW_SECONDS)
        if effect_timestamp <= changed_at + tolerance and abs(effect_timestamp - expected_effect) <= tolerance:
            matched = start, duration
    return matched


def _stabilize_request_order(
    actions: list[dict[str, object]],
    *,
    action_queue_window_seconds: float,
) -> None:
    """消除队列窗口内由服务器事件排序造成的毫秒级请求倒序。

    FFLogs 的瞬发效果事件偶尔会比下一条硬读条的 ``begincast`` 晚几毫秒，
    但动作序列仍明确表示瞬发动作先发生。这里保持该顺序，把后一个请求抬到
    前一个请求的同一时刻；随后由状态机队列处理锁。超过配置队列窗口的倒序
    不是网络抖动，直接报错，禁止把真实时序问题静默压平。
    """
    if action_queue_window_seconds < 0.0:
        raise ValueError("action_queue_window_seconds must be non-negative")

    previous_request: float | None = None
    for index, action in enumerate(actions):
        request = float(action["request_timestamp"])
        adjustment = 0.0
        if previous_request is not None and request < previous_request:
            adjustment = previous_request - request
            if adjustment > action_queue_window_seconds + SCENE_EPSILON:
                raise ValueError(
                    "inferred action request order exceeds action queue window: "
                    f"index={index}, action={action['action_key']}, "
                    f"previous={previous_request:.4f}, request={request:.4f}, "
                    f"delta={adjustment:.4f}, window={action_queue_window_seconds:.4f}"
                )
            request = previous_request
            action["request_timestamp"] = request
        action["request_order_adjustment_seconds"] = adjustment
        previous_request = request


def _scale_nominal_cast(
    nominal_cast: float,
    *,
    actual_base_gcd: float,
    skill_table_base_gcd: float,
) -> float:
    """按实测基础 GCD 缩放技能表标称读条时长（对照状态机的 ScaleNominalGcdSeconds）。"""
    if skill_table_base_gcd <= 0:
        return nominal_cast
    return nominal_cast * actual_base_gcd / skill_table_base_gcd


def detect_gcd_from_logs(
    events: list[dict[str, object]],
    source_id: int,
    *,
    gcd_detection: GcdDetectionConfig,
    haste_multiplier: float | None = None,
    skill_table_base_gcd: float = 2.5,
) -> float:
    """依次采用非急速读条时长、非急速起读间隔、急速起读间隔和普通施放间隔。"""
    casts, begins, durations, haste_windows = [], [], [], []
    for event in events:
        if event.get("sourceID") != source_id:
            continue
        event_type = event.get("type")
        if event_type in {"cast", "begincast"} and get_ability_id(event) == gcd_detection.probe_skill_game_id:
            timestamp = int(event["timestamp"])
            if event_type == "cast":
                casts.append(timestamp)
            else:
                begins.append(timestamp)
                duration = int(event.get("duration") or 0)
                if duration > 0:
                    durations.append((timestamp, duration))
        elif (event_type == "applybuff" and event.get("targetID") == source_id
              and get_ability_id(event) in gcd_detection.haste_excluded_buff_game_ids):
            start = int(event["timestamp"])
            haste_windows.append((start, start + int(event.get("duration", 20000))))

    haste_periods = merge_intervals(haste_windows)
    nominal_cast = gcd_detection.probe_skill_cast_time_seconds
    if nominal_cast:
        estimates = [
            duration / 1000.0 / nominal_cast * skill_table_base_gcd
            for timestamp, duration in durations
            if not any(start <= timestamp <= end for start, end in haste_periods)
        ]
        if len(estimates) >= gcd_detection.min_probe_casts:
            return statistics.median(estimates)

    mode_ms = _estimate_gcd_mode_ms(begins, haste_periods, gcd_detection)
    if mode_ms is not None:
        return mode_ms / 1000.0
    if haste_multiplier is not None:
        if not math.isfinite(haste_multiplier) or haste_multiplier <= 0.0:
            raise ValueError("haste_multiplier must be > 0")
        mode_ms = _estimate_gcd_mode_ms(begins, haste_periods, gcd_detection, hasted=True)
        if mode_ms is not None:
            return mode_ms / 1000.0 / haste_multiplier

    mode_ms = _estimate_gcd_mode_ms(casts, haste_periods, gcd_detection)
    return gcd_detection.fallback_seconds if mode_ms is None else mode_ms / 1000.0


def _estimate_gcd_mode_ms(
    timestamps: list[int],
    haste_periods: tuple[tuple[float, float], ...],
    config: GcdDetectionConfig,
    *,
    hasted: bool = False,
) -> float | None:
    """只统计同一速度区间内、落在直方图范围内的有效间隔。"""
    if len(timestamps) < config.min_probe_casts:
        return None
    bins: dict[int, list[int]] = defaultdict(list)
    for previous, current in pairwise(sorted(timestamps)):
        gap = current - previous
        if not config.histogram_lower_ms <= gap < config.histogram_upper_ms:
            continue
        if hasted:
            if not any(start <= previous and current <= end for start, end in haste_periods):
                continue
        elif any(previous < end and current > start for start, end in haste_periods):
            continue
        index = (gap - config.histogram_lower_ms) // config.histogram_bin_width_ms
        bins[index].append(gap)
    if sum(map(len, bins.values())) < config.min_gap_samples:
        return None
    # 同频时取较小的分箱，使用箱内样本中位数避免分箱中心带来的累积漂移。
    peak = min(bins, key=lambda index: (-len(bins[index]), index))
    return statistics.median(bins[peak])
