"""项目路径、环境变量和 YAML 配置入口。"""

from __future__ import annotations

import math
import os
import sys
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

from .yaml import read_yaml

# 源码安装和工作区 .venv 中的 wheel 共用仓库配置，不依赖启动目录。
PROJECT_ROOT = next(
    (
        root
        for root in Path(__file__).resolve().parents
        if (root / "config/default.yaml").is_file()
    ),
    Path(sys.prefix).parent,
)
SCHEMA_CONFIG_PATH = PROJECT_ROOT / "config" / "schema.yaml"
PROJECT_JOB_TAG_ENV = "FFXIV_JOB_TAG"
PROJECT_MODEL_VARIANT_ENV = "FFXIV_MODEL_VARIANT"
TENSORBOARD_PORT_ENV = "TENSORBOARD_PORT"
DEFAULT_TENSORBOARD_PORT = 6006


@lru_cache(maxsize=1)
def load_schema_config() -> dict[str, object]:
    """读取 Python 和 Rust 共用的上下文契约。"""
    return read_yaml(SCHEMA_CONFIG_PATH)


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


def parse_positive_number(value: object, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(number) or (number < 0 if allow_zero else number <= 0):
        bound = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{name} must be {bound} and finite")
    return number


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
