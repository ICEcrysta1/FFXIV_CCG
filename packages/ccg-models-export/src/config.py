"""ONNX 导出、发布门禁与回放共享的根目录 `.env` 配置。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ccg_config import project
from ccg_config.onnx import ORT_PROVIDER_CUDA
from ccg_config.project import (
    load_root_dotenv,
    optional_text,
    resolve_env_bool,
    resolve_env_float,
    resolve_env_int,
    resolve_env_path,
    resolve_project_path,
)
from ccg_contracts.policy import resolve_policy_checkpoint_path
from ccg_contracts.precision import PRECISION_BF16, normalize_model_precision

AUTOREGRESSIVE_REPLAY_ORT_PROVIDER_ENV = "AUTOREGRESSIVE_REPLAY_ORT_PROVIDER"

ONNX_EXPORT_DEPLOYMENT_PROFILE_ENV = "ONNX_EXPORT_DEPLOYMENT_PROFILE"
ONNX_EXPORT_OPSET_ENV = "ONNX_EXPORT_OPSET"
ONNX_EXPORT_PRECISION_ENV = "ONNX_EXPORT_PRECISION"
ONNX_EXPORT_VALIDATION_DEVICES_ENV = "ONNX_EXPORT_VALIDATION_DEVICES"
ONNX_EXPORT_OVERWRITE_ENV = "ONNX_EXPORT_OVERWRITE"

ONNX_PARITY_EMPTY_MAX_STEPS_ENV = "ONNX_PARITY_EMPTY_MAX_STEPS"
ONNX_PARITY_EMPTY_MAX_GCDS_ENV = "ONNX_PARITY_EMPTY_MAX_GCDS"
ONNX_PARITY_EMPTY_REPORT_ENV = "ONNX_PARITY_EMPTY_REPORT"
ONNX_PARITY_SCENE_MAX_STEPS_ENV = "ONNX_PARITY_SCENE_MAX_STEPS"
ONNX_PARITY_SCENE_REPORT_ENV = "ONNX_PARITY_SCENE_REPORT"
ONNX_PARITY_TOLERANCE_ENV = "ONNX_PARITY_TOLERANCE"


RELEASE_EMPTY_MIN_GCDS = 128
RELEASE_SCENE_MIN_ACTIONS = 100
RELEASE_EMPTY_ACTIONS_PER_GCD_BUDGET = 4
RELEASE_EMPTY_ACTION_BUDGET_RESERVE = 32


def minimum_empty_action_budget(max_gcds: int) -> int:
    """为每个 GCD 的动作与强制首步、额外 weave 留出正式门禁预算。"""
    resolved_gcds = int(max_gcds)
    if resolved_gcds < 1:
        raise ValueError(f"max_gcds must be >= 1, got {max_gcds}")
    return (
        resolved_gcds * RELEASE_EMPTY_ACTIONS_PER_GCD_BUDGET
        + RELEASE_EMPTY_ACTION_BUDGET_RESERVE
    )


@dataclass(frozen=True)
class OnnxExportConfig:
    """一次 ONNX 图导出的完整配置。"""

    checkpoint_path: Path
    output_dir: Path
    deployment_profile_path: Path | None
    opset: int
    precision: str
    ort_provider: str
    validation_devices: tuple[str, ...]
    overwrite: bool


@dataclass(frozen=True)
class OnnxParityConfig:
    """两项正式 PT/ORT parity 门禁的运行参数。"""

    empty_max_steps: int
    empty_max_gcds: int
    empty_report_path: Path
    scene_max_steps: int
    scene_report_path: Path
    tolerance: float | None


def load_export_config(
    *,
    checkpoint: Path | None = None,
    output_dir: Path | None = None,
    deployment_profile: Path | None = None,
    opset: int | None = None,
    precision: str | None = None,
    ort_provider: str | None = None,
    validation_devices: str | tuple[str, ...] | None = None,
    overwrite: bool | None = None,
) -> OnnxExportConfig:
    """合并 CLI 临时覆盖和根目录 `.env`；CLI 始终优先。"""
    load_root_dotenv()
    checkpoint_path = (
        resolve_project_path(checkpoint)
        if checkpoint is not None
        else resolve_policy_checkpoint_path().resolve()
    )
    resolved_precision = normalize_model_precision(
        precision if precision is not None else os.environ.get(ONNX_EXPORT_PRECISION_ENV, PRECISION_BF16),
        field_name=ONNX_EXPORT_PRECISION_ENV,
    )
    package_dir = resolve_onnx_package_path(explicit=output_dir, checkpoint_path=checkpoint_path)
    if package_dir.is_file() or package_dir.suffix.lower() == ".onnx":
        raise ValueError(f"--output-dir requires a deployment directory: {package_dir}")
    return OnnxExportConfig(
        checkpoint_path=checkpoint_path,
        output_dir=package_dir,
        deployment_profile_path=resolve_env_path(
            ONNX_EXPORT_DEPLOYMENT_PROFILE_ENV,
            explicit=deployment_profile,
        ),
        opset=resolve_env_int(ONNX_EXPORT_OPSET_ENV, explicit=opset, default=18),
        precision=resolved_precision,
        ort_provider=resolve_ort_provider(ort_provider),
        validation_devices=_validation_devices(validation_devices),
        overwrite=resolve_env_bool(ONNX_EXPORT_OVERWRITE_ENV, explicit=overwrite, default=False),
    )


def load_parity_config() -> OnnxParityConfig:
    """读取正式空场景与实战 parity 门禁参数。"""
    load_root_dotenv()
    empty_max_gcds = resolve_env_int(
        ONNX_PARITY_EMPTY_MAX_GCDS_ENV, default=RELEASE_EMPTY_MIN_GCDS,
    )
    return OnnxParityConfig(
        empty_max_steps=resolve_env_int(
            ONNX_PARITY_EMPTY_MAX_STEPS_ENV,
            default=minimum_empty_action_budget(empty_max_gcds),
        ),
        empty_max_gcds=empty_max_gcds,
        empty_report_path=resolve_env_path(
            ONNX_PARITY_EMPTY_REPORT_ENV,
            default="artifacts/onnx_parity_bf16_empty_128gcd.json",
        ),
        scene_max_steps=resolve_env_int(ONNX_PARITY_SCENE_MAX_STEPS_ENV, default=RELEASE_SCENE_MIN_ACTIONS),
        scene_report_path=resolve_env_path(
            ONNX_PARITY_SCENE_REPORT_ENV,
            default="artifacts/onnx_parity_bf16_scene_100.json",
        ),
        tolerance=resolve_env_float(ONNX_PARITY_TOLERANCE_ENV, nonnegative=True),
    )


def resolve_ort_provider(explicit: str | None) -> str:
    """导出和回放使用相同的执行提供程序与默认值。"""
    raw = explicit if explicit is not None else os.environ.get(
        AUTOREGRESSIVE_REPLAY_ORT_PROVIDER_ENV, ORT_PROVIDER_CUDA
    )
    provider = raw.strip()
    if not provider:
        raise ValueError(f"{AUTOREGRESSIVE_REPLAY_ORT_PROVIDER_ENV} must not be empty")
    return provider


def resolve_onnx_package_path(
    *,
    explicit: Path | str | None,
    checkpoint_path: Path | None = None,
) -> Path:
    """解析共用部署包路径：只用显式入参，否则按 checkpoint 目录结构推导。

    旧版 `.env` 的 `AUTOREGRESSIVE_REPLAY_ONNX_PACKAGE` 已不再读取：显式选择
    checkpoint 后部署包必须跟随该 checkpoint，避免选错模型时写错或覆盖旧部署包。
    """
    if explicit:
        raw = optional_text(explicit)
        if not raw:
            raise ValueError("ONNX deployment package path must not be blank")
        return resolve_project_path(raw)
    if checkpoint_path is None:
        raise ValueError(
            "ONNX deployment package path requires an explicit path or a checkpoint"
        )
    return derive_onnx_output_dir(checkpoint_path, project_root=project.PROJECT_ROOT)


def derive_onnx_output_dir(checkpoint_path: Path, *, project_root: Path) -> Path:
    """把 artifacts/checkpoints/<job>/<run> 映射到 artifacts/exports/<job>/<run>。"""
    checkpoint_path = Path(checkpoint_path).resolve()
    checkpoint_root = (Path(project_root) / "artifacts" / "checkpoints").resolve()
    try:
        relative_parent = checkpoint_path.relative_to(checkpoint_root).parent
    except ValueError as exc:
        raise ValueError(
            f"cannot derive ONNX output from checkpoint outside {checkpoint_root}; "
            "place the checkpoint under artifacts/checkpoints/<job>/<run>/ "
            "or pass an explicit output directory"
        ) from exc
    if len(relative_parent.parts) < 2:
        raise ValueError(
            "checkpoint path must follow artifacts/checkpoints/<job>/<run>/<file>.pt "
            "or pass an explicit output directory"
        )
    return (Path(project_root) / "artifacts" / "exports" / relative_parent).resolve()


def _validation_devices(
    explicit: str | tuple[str, ...] | None,
) -> tuple[str, ...]:
    raw: str | tuple[str, ...] = (
        explicit
        if explicit is not None
        else os.environ.get(ONNX_EXPORT_VALIDATION_DEVICES_ENV, "cuda")
    )
    values = (
        tuple(value.strip() for value in raw.split(",") if value.strip())
        if isinstance(raw, str)
        else tuple(str(value).strip() for value in raw if str(value).strip())
    )
    if not values or any(value not in {"cpu", "cuda"} for value in values):
        raise ValueError(
            f"{ONNX_EXPORT_VALIDATION_DEVICES_ENV} only supports comma-separated "
            f"cpu,cuda, got {raw!r}"
        )
    return values
