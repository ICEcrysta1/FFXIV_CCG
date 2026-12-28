"""Boss 停手窗口检测。"""

from __future__ import annotations

from .actions import (
    _collect_begincasts,
    _take_begincast,
    get_ability_id,
)

# 停手端点的动作仍可命中，边界内缩量默认采用动作队列窗口。
DOWNTIME_BOUNDARY_MARGIN = 0.05


def _collect_party_cast_actions(
    report: dict[str, object], *, fight_start: float, fight_end: float,
    match_tolerance_seconds: float,
) -> list[dict[str, object]] | None:
    """收集本场敌对施法，停手边界使用施法和配对的起读时刻。"""
    friendlies, enemies = report.get("friendlies"), report.get("enemies")
    fight_id = report.get("fight_id")
    if fight_id is None:
        fights = report.get("fights", [])
        if len(fights) == 1:
            fight_id = fights[0].get("id")
    # 旧的手工载荷没有完整原始角色表，保留原有单玩家动作退回路径。
    if not friendlies or not enemies or fight_id is None:
        return None

    def in_fight(actor):
        return any(member.get("id") == fight_id for member in actor.get("fights", []))

    players = {actor["id"] for actor in friendlies if in_fight(actor)
               and actor.get("type") not in {"Pet", "NPC", "Boss", "LimitBreak"}
               and actor.get("petOwner") is None}
    targets = {actor["id"] for actor in enemies if in_fight(actor)
               and actor.get("type") != "Pet" and actor.get("petOwner") is None}
    friends = {actor["id"] for actor in friendlies}
    friends.update(actor["id"] for actor in report.get("friendlyPets", ()))
    events_by_player = {actor_id: [] for actor_id in players}
    attack_packets = set()
    settled_hits = set()
    calculated_hits = set()
    for event in report.get("events", []):
        if (not isinstance(event, dict) or event.get("sourceID") not in players
                or event.get("fight", fight_id) != fight_id):
            continue
        source = event["sourceID"]
        kind = event.get("type")
        if kind in {"cast", "begincast"}:
            events_by_player[source].append(event)
        elif kind in {"damage", "calculateddamage"} and not event.get("tick"):
            packet = event.get("packetID")
            target = event.get("targetID")
            amount = event.get("amount")
            if (packet is not None and type(target) is int and target > 0 and target not in friends
                    and (target in targets or event.get("targetIsFriendly") is False)
                    and type(amount) in {int, float}
                    and (skill_id := get_ability_id(event))):
                cast_key = (source, skill_id, packet)
                hit = (*cast_key, target)
                if kind == "damage":
                    settled_hits.add(hit)
                    if amount > 0:
                        attack_packets.add(cast_key)
                elif amount > 0:
                    calculated_hits.add(hit)

    # 最终结算覆盖同一目标的计算伤害。
    attack_packets.update(hit[:3] for hit in calculated_hits - settled_hits)

    result = []
    for actor_id, events in events_by_player.items():
        begincasts = _collect_begincasts(events, actor_id)
        for event in sorted(events, key=lambda item: item["timestamp"]):
            if event.get("type") != "cast":
                continue
            timestamp = float(event["timestamp"]) / 1000.0
            if not fight_start <= timestamp <= fight_end:
                continue
            skill_id = get_ability_id(event)
            if event.get("targetID") not in targets and (actor_id, skill_id, event.get("packetID")) not in attack_packets:
                continue
            begin = _take_begincast(
                begincasts.get(skill_id),
                effect_timestamp=timestamp, match_tolerance_seconds=match_tolerance_seconds,
            )
            # 左界仍取 cast；右界优先起读时刻，瞬发或缺少有效起读时退回 cast。
            result.append({"timestamp": timestamp, "request_timestamp": begin[0] if begin else timestamp,
                           "is_damaging": True})
    return sorted(result, key=lambda action: action["timestamp"])


def detect_downtime_windows(
    actions: list[dict[str, object]],
    *,
    fight_start: float,
    fight_end: float,
    gap_seconds: float,
    boundary_margin: float = DOWNTIME_BOUNDARY_MARGIN,
) -> list[dict[str, float]]:
    """通过攻击事件间隔检测 Boss 停手窗口。

    正式载荷左界取停手前最后一个 cast；右界取恢复段中最早的配对起读时刻，
    没有有效 begincast 的动作使用 cast，再以 boundary_margin 内缩窗口。
    缺少完整角色表的手工载荷沿用个人动作的请求时刻退回路径。
    """
    damaging_actions = sorted(
        (action for action in actions if action["is_damaging"]),
        key=lambda action: action["timestamp"],
    )
    phases = []
    for action in damaging_actions:
        if not phases or float(action["timestamp"]) - float(phases[-1][-1]["timestamp"]) > gap_seconds:
            phases.append([])
        phases[-1].append(action)

    windows = []

    def add_window(start: float, end: float) -> None:
        start += boundary_margin
        end -= boundary_margin
        if start < end:
            windows.append({"start": start, "end": end, "duration": end - start})

    previous = fight_start
    for phase in phases:
        # 恢复段第一发完成的动作未必最早起读。即使只有一次攻击，也必须保留它两侧的可选中区间。
        if float(phase[0]["timestamp"]) - previous > gap_seconds:
            add_window(previous, min(float(action["request_timestamp"]) for action in phase))
        previous = float(phase[-1]["timestamp"])
    if not phases or fight_end - previous > gap_seconds:
        add_window(previous, fight_end)
    return windows
