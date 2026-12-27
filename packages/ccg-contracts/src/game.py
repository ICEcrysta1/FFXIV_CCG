"""系统和职业的静态配置、字段约束与技能索引。"""

from __future__ import annotations

import math
from collections.abc import Collection
from dataclasses import dataclass
from enum import Enum
from functools import cache
from pathlib import Path

from ccg_config.project import (
    PROJECT_ROOT,
    parse_strict_bool,
    resolve_project_job_tag,
    resolve_project_path,
)
from ccg_config.yaml import read_yaml, reject_unknown_keys

from .policy_actions import PolicyActionDefinition, parse_policy_actions

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default.yaml"


class ActionKind(str, Enum):
    """技能的 GCD 或 oGCD 类型。"""

    GCD = "gcd"
    OGCD = "ogcd"


@dataclass(frozen=True)
class StatusDefinition:
    key: str
    game_id: int
    duration: float
    max_stacks: int = 1

    def __post_init__(self) -> None:
        if self.max_stacks < 1:
            raise ValueError(
                f"StatusDefinition {self.key}: max_stacks must be >= 1, got {self.max_stacks}"
            )


@dataclass(frozen=True)
class SkillDefinition:
    key: str
    game_id: int
    name: str
    kind: ActionKind
    behavior: str
    potency: int = 0
    value: float = 1.0
    # value 是训练辅助值；职业状态机可以基于运行时状态解析动作 value，但不改写共享技能定义。
    cast_time: float = 0.0
    recast_time: float = 2.5
    mp_cost: int | str = 0
    mp_cost_floor: int = 0
    cooldown: float = 0.0
    charges: int = 1
    enabled: bool = True
    max_targets: int = 1
    aoe_secondary_reduction: float = 1.0
    dot_potency: int = 0
    dot_duration: float = 0.0
    dot_key: str | None = None
    requires_target: bool = False
    applies_statuses: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.mp_cost, str) and self.mp_cost != "full":
            raise ValueError(
                f"unsupported mp_cost semantic for skill {self.key}: {self.mp_cost}"
            )
        if not 0 <= self.aoe_secondary_reduction <= 1:
            raise ValueError(
                f"skill {self.key}: aoe_secondary_reduction must be between 0 and 1, "
                f"got {self.aoe_secondary_reduction}"
            )
        if not math.isfinite(self.value) or self.value <= 0:
            raise ValueError(
                f"skill {self.key}: value must be a positive finite number, got {self.value}"
            )


@dataclass(frozen=True)
class RuntimeConfig:
    job_tag: str
    strict_validation: bool
    system_config_path: Path
    job_config_path: Path


@dataclass(frozen=True)
class EngineTimingConfig:
    # 容量一动作队列窗口：状态机据此保留一个待执行动作并在就绪时刻自动提交。
    action_queue_window_seconds: float


@dataclass(frozen=True)
class EngineResourceConfig:
    max_mp: int


@dataclass(frozen=True)
class SystemPotencyConfig:
    burst_potion_multiplier: float
    raid_buff_window_multiplier: float


@dataclass(frozen=True)
class SystemMpRecoveryConfig:
    tick_interval_seconds: float
    in_combat_amount: int
    revival_ratio: float


@dataclass(frozen=True)
class JobConfig:
    key: str
    name: str
    timing: dict[str, float]
    resource_limits: dict[str, float]
    resource_time_fields: tuple[str, ...]
    statuses: dict[str, StatusDefinition]
    skills: tuple[SkillDefinition, ...]

    def __post_init__(self) -> None:
        duration = self.timing.get("wildfire_duration")
        limit = self.resource_limits.get("wildfire_remaining")
        if (
            duration is not None
            and limit is not None
            and not math.isclose(duration, limit, rel_tol=0.0, abs_tol=1e-9)
        ):
            raise ValueError(
                "job config wildfire_duration and resources.wildfire_remaining.max_value "
                f"must match, got {duration} and {limit}"
            )


@dataclass(frozen=True)
class SystemConfig:
    base_gcd: float
    skill_table_base_gcd: float
    mp_recovery: SystemMpRecoveryConfig
    potency: SystemPotencyConfig
    raid_buff_window_marker_skills: tuple[str, ...]
    raid_buff_window_duration: float
    statuses: dict[str, StatusDefinition]
    skills: tuple[SkillDefinition, ...]

    def __post_init__(self) -> None:
        markers = self.raid_buff_window_marker_skills
        if not markers:
            raise ValueError("raid_buff_window.marker_skills must not be empty")
        if len(set(markers)) != len(markers):
            raise ValueError(
                "raid_buff_window.marker_skills must not contain duplicates"
            )
        if self.raid_buff_window_duration <= 0:
            raise ValueError("raid_buff_window.duration_seconds must be positive")


@dataclass(frozen=True)
class ProjectConfig:
    name: str
    version: str
    runtime: RuntimeConfig
    engine_timing: EngineTimingConfig
    policy_actions: tuple[PolicyActionDefinition, ...]
    engine_resources: EngineResourceConfig
    system: SystemConfig
    job: JobConfig

    def __post_init__(self) -> None:
        _validate_conflicts(
            "status", self.system.statuses.values(), self.job.statuses.values()
        )
        _validate_conflicts("skill", self.system.skills, self.job.skills)
        status_keys = self.system.statuses.keys() | self.job.statuses.keys()
        for source, skills in (
            ("system", self.system.skills),
            ("job", self.job.skills),
        ):
            for skill in skills:
                if skill.behavior == "grant_status" and not skill.applies_statuses:
                    raise ValueError(
                        f"{source} skill {skill.key} uses grant_status but applies_statuses is empty"
                    )
                for key in skill.applies_statuses:
                    if key not in status_keys:
                        raise ValueError(
                            f"{source} skill {skill.key} references unregistered status: {key}"
                        )


def _validate_conflicts(
    kind: str,
    system: Collection[StatusDefinition | SkillDefinition],
    job: Collection[StatusDefinition | SkillDefinition],
) -> None:
    duplicate_keys = sorted({item.key for item in system} & {item.key for item in job})
    if duplicate_keys:
        raise ValueError(
            f"duplicate {kind} keys across system/job config: {', '.join(duplicate_keys)}"
        )
    system_ids = {item.game_id: item.key for item in system}
    for item in job:
        if item.game_id in system_ids:
            raise ValueError(
                f"duplicate {kind} game_id across system/job config: "
                f"{item.game_id} ({system_ids[item.game_id]}, {item.key})"
            )


class SkillBook:
    """当前职业的技能查询表。"""

    def __init__(self, skills: tuple[SkillDefinition, ...]):
        self._ordered = skills
        self._by_key: dict[str, SkillDefinition] = {}
        self._by_game_id: dict[int, SkillDefinition] = {}
        for skill in skills:
            if skill.key in self._by_key:
                raise ValueError(f"duplicate skill key: {skill.key}")
            if skill.game_id in self._by_game_id:
                raise ValueError(f"duplicate skill game_id: {skill.game_id}")
            self._by_key[skill.key] = skill
            self._by_game_id[skill.game_id] = skill

    @classmethod
    def from_project_config(cls, project_config: ProjectConfig) -> SkillBook:
        return cls(project_config.system.skills + project_config.job.skills)

    def get(self, ref: str | int) -> SkillDefinition:
        if isinstance(ref, str):
            return self._by_key[ref]
        return self._by_game_id[ref]

    def enabled_skills(
        self, kind: ActionKind | None = None
    ) -> tuple[SkillDefinition, ...]:
        return tuple(
            skill
            for skill in self._ordered
            if skill.enabled and (kind is None or skill.kind == kind)
        )

    def keys(self) -> tuple[str, ...]:
        return tuple(skill.key for skill in self._ordered)

    def __contains__(self, ref: str | int) -> bool:
        if isinstance(ref, str):
            return ref in self._by_key
        return ref in self._by_game_id


def _job_paths(runtime: dict) -> dict[str, str]:
    reject_unknown_keys(runtime, {"strict_validation", "system_config", "job_configs"}, section="runtime")
    paths = runtime.get("job_configs", {})
    if not isinstance(paths, dict):
        raise TypeError("runtime.job_configs must be a mapping")
    return {str(tag): path for tag, path in paths.items()}


def resolve_registered_job_tags() -> tuple[str, ...]:
    """从项目总配置读取已注册的职业。"""
    return tuple(_job_paths(read_yaml(DEFAULT_CONFIG_PATH)["runtime"]))


@dataclass(frozen=True)
class DecisionTiming:
    post_gcd_delay_seconds: float
    instant_gcd_delay_seconds: float
    gcd_request_lead_seconds: float
    ogcd_interval_seconds: float
    weave_reserve_seconds: float


def _load_timing_settings(path: Path) -> dict[str, object]:
    timing = read_yaml(path)
    reject_unknown_keys(timing, {"engine_timing", "decision_timing", "policy_actions"}, section="gcd-ogcd")
    reject_unknown_keys(timing["engine_timing"], EngineTimingConfig.__dataclass_fields__, section="engine_timing")
    reject_unknown_keys(timing.get("decision_timing", {}), DecisionTiming.__dataclass_fields__, section="decision_timing")
    return timing


@cache
def decision_timing() -> DecisionTiming:
    """读取引擎和在线调度共用的决策时钟。"""
    ogcd = _load_timing_settings(DEFAULT_CONFIG_PATH.with_name("gcd-ogcd.yaml"))
    values = ogcd["decision_timing"]
    timing = DecisionTiming(
        post_gcd_delay_seconds=float(values["post_gcd_delay_seconds"]),
        instant_gcd_delay_seconds=float(values["instant_gcd_delay_seconds"]),
        gcd_request_lead_seconds=float(values["gcd_request_lead_seconds"]),
        ogcd_interval_seconds=float(values["ogcd_interval_seconds"]),
        weave_reserve_seconds=float(values["weave_reserve_seconds"]),
    )
    if any(not math.isfinite(value) or value < 0 for value in vars(timing).values()):
        raise ValueError("decision_timing values must be finite and nonnegative")
    if min(timing.post_gcd_delay_seconds, timing.instant_gcd_delay_seconds, timing.ogcd_interval_seconds) <= 0:
        raise ValueError("decision intervals must be positive")
    if timing.gcd_request_lead_seconds > float(
        ogcd["engine_timing"]["action_queue_window_seconds"]
    ):
        raise ValueError("gcd_request_lead_seconds exceeds action queue window")
    return timing


def load_project_config(
    path: Path | None = None, *, job_tag: str | None = None
) -> ProjectConfig:
    """按总配置的注册路径加载系统和职业数据。"""
    path = path or DEFAULT_CONFIG_PATH
    payload = read_yaml(path)
    reject_unknown_keys(payload, {"project", "runtime", "engine_resources"}, section="project config")
    reject_unknown_keys(payload["project"], {"name", "version"}, section="project")
    reject_unknown_keys(payload["engine_resources"], EngineResourceConfig.__dataclass_fields__, section="engine_resources")
    windows = _load_timing_settings(path.with_name("gcd-ogcd.yaml"))
    runtime = payload["runtime"]
    tag = resolve_project_job_tag(explicit=job_tag)
    paths = _job_paths(runtime)
    if paths.get(tag) is None:
        supported = ", ".join(sorted(paths))
        raise ValueError(f"no job config registered for {tag!r}; supported={supported}")
    settings = RuntimeConfig(
        job_tag=tag,
        strict_validation=parse_strict_bool(
            runtime.get("strict_validation", True),
            field_name="runtime.strict_validation",
        ),
        system_config_path=resolve_project_path(runtime["system_config"]),
        job_config_path=resolve_project_path(paths[tag]),
    )
    job = _build_job_config(read_yaml(settings.job_config_path))
    if job.key != tag:
        raise ValueError(f"loaded config job {job.key!r} != requested {tag!r}")
    return ProjectConfig(
        name=payload["project"]["name"],
        version=str(payload["project"]["version"]),
        runtime=settings,
        policy_actions=parse_policy_actions(windows),
        engine_timing=EngineTimingConfig(
            action_queue_window_seconds=float(
                windows["engine_timing"]["action_queue_window_seconds"]
            ),
        ),
        engine_resources=EngineResourceConfig(
            max_mp=int(payload["engine_resources"]["max_mp"])
        ),
        system=_build_system_config(read_yaml(settings.system_config_path)),
        job=job,
    )


def _build_system_config(payload: dict) -> SystemConfig:
    reject_unknown_keys(
        payload, {"timing", "potency", "raid_buff_window", "mp_recovery", "statuses", "skills", "description"},
        section="system",
    )
    timing = payload["timing"]
    potency = payload.get("potency", {})
    buffs = payload["raid_buff_window"]
    recovery = payload["mp_recovery"]
    reject_unknown_keys(timing, {"base_gcd", "skill_table_base_gcd"}, section="system.timing")
    reject_unknown_keys(potency, SystemPotencyConfig.__dataclass_fields__, section="system.potency")
    reject_unknown_keys(buffs, {"marker_skills", "duration_seconds"}, section="system.raid_buff_window")
    reject_unknown_keys(recovery, SystemMpRecoveryConfig.__dataclass_fields__, section="system.mp_recovery")
    try:
        revival_ratio = float(recovery["revival_ratio"])
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            "mp_recovery.revival_ratio must be a finite number between 0 and 1"
        ) from error
    if not 0 <= revival_ratio <= 1:
        raise ValueError(
            "mp_recovery.revival_ratio must be a finite number between 0 and 1"
        )
    return SystemConfig(
        base_gcd=float(timing["base_gcd"]),
        skill_table_base_gcd=float(timing["skill_table_base_gcd"]),
        mp_recovery=SystemMpRecoveryConfig(
            tick_interval_seconds=float(recovery["tick_interval_seconds"]),
            in_combat_amount=int(recovery["in_combat_amount"]),
            revival_ratio=revival_ratio,
        ),
        potency=SystemPotencyConfig(
            burst_potion_multiplier=float(potency.get("burst_potion_multiplier", 1.05)),
            raid_buff_window_multiplier=float(
                potency.get("raid_buff_window_multiplier", 1.10)
            ),
        ),
        raid_buff_window_marker_skills=tuple(
            str(key) for key in buffs["marker_skills"]
        ),
        raid_buff_window_duration=float(buffs["duration_seconds"]),
        statuses=_build_status_definitions(payload.get("statuses", {})),
        skills=_build_skill_definitions(payload.get("skills", {})),
    )


def _build_job_config(payload: dict) -> JobConfig:
    reject_unknown_keys(payload, {"job", "timing", "resources", "statuses", "skills", "description"}, section="job config")
    reject_unknown_keys(payload["job"], {"key", "name"}, section="job")
    resources = payload.get("resources")
    if resources is None:
        resources = {}
    if not isinstance(resources, dict):
        raise TypeError("job resources must be a mapping")
    limits = {}
    time_fields = []
    for key, resource in resources.items():
        reject_unknown_keys(resource, {"max_value", "unit"}, section=f"job resource {key!r}")
        if "max_value" not in resource:
            raise ValueError(f"job resource {key!r} is missing max_value")
        maximum = float(resource["max_value"])
        if not math.isfinite(maximum) or maximum <= 0:
            raise ValueError(
                f"job resource {key!r}: max_value must be positive and finite, got {maximum!r}"
            )
        limits[str(key)] = maximum
        unit = resource.get("unit", "count")
        if unit not in {"count", "seconds"}:
            raise ValueError(f"job resource {key!r}: unit must be count or seconds")
        if unit == "seconds":
            time_fields.append(str(key))
    return JobConfig(
        key=payload["job"]["key"],
        name=payload["job"]["name"],
        timing={key: float(value) for key, value in payload["timing"].items()},
        resource_limits=limits,
        resource_time_fields=tuple(time_fields),
        statuses=_build_status_definitions(payload.get("statuses", {})),
        skills=_build_skill_definitions(payload.get("skills", {})),
    )


def _build_status_definitions(raw_statuses: dict) -> dict[str, StatusDefinition]:
    statuses = {}
    for key, payload in raw_statuses.items():
        reject_unknown_keys(payload, StatusDefinition.__dataclass_fields__.keys() - {"key"}, section=f"status {key!r}")
        statuses[key] = StatusDefinition(
            key=key,
            game_id=int(payload["game_id"]),
            duration=float(payload["duration"]),
            max_stacks=int(payload.get("max_stacks", 1)),
        )
    return statuses


def _build_skill_definitions(raw_skills: dict) -> tuple[SkillDefinition, ...]:
    fields = SkillDefinition.__dataclass_fields__.keys() - {"key"}
    skills = []
    for key, payload in raw_skills.items():
        reject_unknown_keys(payload, fields, section=f"skill {key!r}")
        raw_mp_cost = payload.get("mp_cost", 0)
        mp_cost = raw_mp_cost if isinstance(raw_mp_cost, str) else int(raw_mp_cost)
        potency = int(payload.get("potency", 0))
        dot_potency = int(payload.get("dot_potency", 0))
        skills.append(
            SkillDefinition(
                key=key,
                game_id=int(payload["game_id"]),
                name=payload["name"],
                kind=ActionKind(payload["kind"]),
                behavior=payload["behavior"],
                potency=potency,
                value=float(payload.get("value", 1.0)),
                cast_time=float(payload.get("cast_time", 0.0)),
                recast_time=float(payload.get("recast_time", 2.5)),
                mp_cost=mp_cost,
                mp_cost_floor=int(
                    payload.get(
                        "mp_cost_floor", 0 if isinstance(mp_cost, str) else mp_cost
                    )
                ),
                cooldown=float(payload.get("cooldown", 0.0)),
                charges=int(payload.get("charges", 1)),
                enabled=parse_strict_bool(
                    payload.get("enabled", True), field_name=f"skill {key}.enabled"
                ),
                max_targets=int(payload.get("max_targets", 1)),
                aoe_secondary_reduction=float(
                    payload.get("aoe_secondary_reduction", 1.0)
                ),
                dot_potency=dot_potency,
                dot_duration=float(payload.get("dot_duration", 0.0)),
                dot_key=str(payload["dot_key"])
                if payload.get("dot_key") is not None
                else None,
                requires_target=parse_strict_bool(
                    payload.get("requires_target", potency > 0 or dot_potency > 0),
                    field_name=f"skill {key}.requires_target",
                ),
                applies_statuses=tuple(payload.get("applies_statuses", ())),
                tags=tuple(payload.get("tags", ())),
            )
        )
    return tuple(skills)
