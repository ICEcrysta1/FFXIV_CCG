"""系统和职业的静态配置、字段约束与技能索引。"""

from __future__ import annotations

import math
from collections.abc import Collection
from dataclasses import dataclass
from enum import Enum
from pathlib import Path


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
