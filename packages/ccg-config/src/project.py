"""项目路径、环境变量和 YAML 配置入口。"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv

from .game import (
    ActionKind,
    EngineResourceConfig,
    EngineTimingConfig,
    JobConfig,
    ProjectConfig,
    RuntimeConfig,
    SkillDefinition,
    StatusDefinition,
    SystemConfig,
    SystemMpRecoveryConfig,
    SystemPotencyConfig,
)

# 源码安装和工作区 .venv 中的 wheel 共用仓库配置，不依赖启动目录。
PROJECT_ROOT = next(
    (
        root
        for root in Path(__file__).resolve().parents
        if (root / "config/default.yaml").is_file()
    ),
    Path(sys.prefix).parent,
)
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default.yaml"
SCHEMA_CONFIG_PATH = PROJECT_ROOT / "config" / "schema.yaml"
PROJECT_JOB_TAG_ENV = "FFXIV_JOB_TAG"
PROJECT_MODEL_VARIANT_ENV = "FFXIV_MODEL_VARIANT"
TENSORBOARD_PORT_ENV = "TENSORBOARD_PORT"
DEFAULT_TENSORBOARD_PORT = 6006


def load_yaml_mapping(
    path: Path, *, description: str = "YAML config"
) -> dict[str, object]:
    """按 UTF-8 读取 YAML，空文档表示空映射。"""
    path = Path(path)
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"{description} not found: {path}") from exc
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise TypeError(f"{description} must be a mapping: {path}")
    return payload


@lru_cache(maxsize=1)
def load_schema_config() -> dict[str, object]:
    """读取 Python 和 Rust 共用的上下文契约。"""
    return load_yaml_mapping(SCHEMA_CONFIG_PATH)


def parse_strict_bool(value: object, *, field_name: str) -> bool:
    """避免把非空的否定字符串当作真值。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, (str, int)):
        normalized = str(value).strip().lower()
        if normalized in {"true", "yes", "1"}:
            return True
        if normalized in {"false", "no", "0"}:
            return False
    raise ValueError(
        f"{field_name} must be a boolean (true/yes/1 or false/no/0), got {value!r}"
    )


def optional_text(value: object) -> str | None:
    if value is None:
        return None
    return str(value).strip() or None


def resolve_env_bool(
    env_name: str, *, explicit: bool | None = None, default: bool
) -> bool:
    """命令入口统一加载 .env，显式参数优先于环境变量。"""
    if explicit is not None:
        return explicit
    raw = optional_text(os.environ.get(env_name))
    if raw is None:
        return default
    normalized = raw.lower()
    if normalized in {"on", "off"}:
        return normalized == "on"
    return parse_strict_bool(raw, field_name=env_name)


def resolve_env_int(
    env_name: str,
    *,
    explicit: int | None = None,
    default: int | None = None,
    minimum: int = 1,
) -> int | None:
    raw = explicit if explicit is not None else os.environ.get(env_name)
    if raw is None or (default is None and isinstance(raw, str) and not raw.strip()):
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{env_name} must be an integer, got {raw!r}") from exc
    if value < minimum:
        raise ValueError(f"{env_name} must be >= {minimum}, got {value}")
    return value


def resolve_env_float(
    env_name: str,
    *,
    explicit: float | None = None,
    default: float | None = None,
    nonnegative: bool = False,
) -> float | None:
    raw = explicit if explicit is not None else optional_text(os.environ.get(env_name))
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{env_name} must be a number, got {raw!r}") from exc
    if not math.isfinite(value) or (nonnegative and value < 0):
        constraint = "finite and >= 0" if nonnegative else "finite"
        raise ValueError(f"{env_name} must be {constraint}, got {value}")
    return value


def resolve_env_path(
    env_name: str,
    *,
    explicit: Path | None = None,
    default: str | None = None,
) -> Path | None:
    raw = (
        explicit
        if explicit is not None
        else optional_text(os.environ.get(env_name)) or default
    )
    return None if raw is None else resolve_project_path(raw)


def resolve_project_path(value: object) -> Path:
    """相对路径基于项目根目录解析。"""
    path = Path(str(value))
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def load_root_dotenv() -> Path | None:
    """加载根目录 .env，已有进程环境变量默认优先。"""
    env_path = PROJECT_ROOT / ".env"
    if not env_path.is_file():
        return None
    load_dotenv(env_path)
    return env_path


def resolve_tensorboard_port() -> int:
    """读取本机 TensorBoard 端口，未设置时使用 6006。"""
    load_root_dotenv()
    port = resolve_env_int(TENSORBOARD_PORT_ENV)
    if port is None:
        return DEFAULT_TENSORBOARD_PORT
    if port > 65535:
        raise ValueError(
            f"{TENSORBOARD_PORT_ENV} must be between 1 and 65535, got {port}"
        )
    return port


def _required_setting(env_name: str, explicit: str | None) -> str:
    if explicit is None:
        if env_name not in os.environ:
            load_root_dotenv()
        explicit = os.environ.get(env_name)
    value = optional_text(explicit)
    if value is None:
        raise ValueError(f"missing {env_name}; set it in the project .env")
    return value


def resolve_project_job_tag(*, explicit: str | None = None) -> str:
    """显式职业优先于项目环境中的职业。"""
    return _required_setting(PROJECT_JOB_TAG_ENV, explicit)


def resolve_project_model_variant(*, explicit: str | None = None) -> str:
    """模型变体必须是职业目录下的单级目录名。"""
    variant = _required_setting(PROJECT_MODEL_VARIANT_ENV, explicit)
    variant_path = Path(variant)
    if (
        variant in {".", ".."}
        or variant_path.is_absolute()
        or len(variant_path.parts) != 1
    ):
        raise ValueError(
            f"{PROJECT_MODEL_VARIANT_ENV} must be a single model variant directory name, "
            f"got {variant!r}"
        )
    return variant


def _job_paths(runtime: dict) -> dict[str, str]:
    paths = runtime.get("job_configs", {})
    if not isinstance(paths, dict):
        raise TypeError("runtime.job_configs must be a mapping")
    return {str(tag): path for tag, path in paths.items()}


def resolve_registered_job_tags() -> tuple[str, ...]:
    """从项目总配置读取已注册的职业。"""
    return tuple(_job_paths(load_yaml_mapping(DEFAULT_CONFIG_PATH)["runtime"]))


@dataclass(frozen=True)
class DecisionTiming:
    post_gcd_delay_seconds: float
    gcd_request_lead_seconds: float
    ogcd_interval_seconds: float


@lru_cache(maxsize=1)
def decision_timing() -> DecisionTiming:
    """调用方从 YAML 读取决策时序，状态机不模拟动画锁。"""
    config = load_yaml_mapping(DEFAULT_CONFIG_PATH)
    values = config["decision_timing"]
    timing = DecisionTiming(
        **{key: float(values[key]) for key in DecisionTiming.__dataclass_fields__}
    )
    if any(not math.isfinite(value) or value < 0 for value in vars(timing).values()):
        raise ValueError("decision_timing values must be finite and nonnegative")
    if timing.ogcd_interval_seconds <= 0:
        raise ValueError("ogcd_interval_seconds must be positive")
    if timing.gcd_request_lead_seconds > float(
        config["engine_timing"]["action_queue_window_seconds"]
    ):
        raise ValueError("gcd_request_lead_seconds exceeds action queue window")
    return timing


def load_project_config(
    path: Path | None = None, *, job_tag: str | None = None
) -> ProjectConfig:
    """按总配置的注册路径加载系统和职业数据。"""
    payload = load_yaml_mapping(path or DEFAULT_CONFIG_PATH)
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
    return ProjectConfig(
        name=payload["project"]["name"],
        version=str(payload["project"]["version"]),
        runtime=settings,
        engine_timing=EngineTimingConfig(
            action_queue_window_seconds=float(
                payload["engine_timing"]["action_queue_window_seconds"]
            ),
        ),
        engine_resources=EngineResourceConfig(
            max_mp=int(payload["engine_resources"]["max_mp"])
        ),
        system=_build_system_config(load_yaml_mapping(settings.system_config_path)),
        job=_build_job_config(load_yaml_mapping(settings.job_config_path)),
    )


def _build_system_config(payload: dict) -> SystemConfig:
    timing = payload["timing"]
    potency = payload.get("potency", {})
    buffs = payload["raid_buff_window"]
    recovery = payload["mp_recovery"]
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
    resources = payload.get("resources")
    if resources is None:
        resources = {}
    if not isinstance(resources, dict):
        raise TypeError("job resources must be a mapping")
    limits = {}
    time_fields = []
    for key, resource in resources.items():
        if not isinstance(resource, dict):
            raise TypeError(f"job resource {key!r} must be a mapping")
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
    return {
        key: StatusDefinition(
            key=key,
            game_id=int(payload["game_id"]),
            duration=float(payload["duration"]),
            max_stacks=int(payload.get("max_stacks", 1)),
        )
        for key, payload in raw_statuses.items()
    }


def _build_skill_definitions(raw_skills: dict) -> tuple[SkillDefinition, ...]:
    skills = []
    for key, payload in raw_skills.items():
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
