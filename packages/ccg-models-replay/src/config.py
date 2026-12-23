"""自回归回放的命令行和根目录 `.env` 配置。"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ccg_config.json import read_json
from ccg_config.json_br import is_brotli_json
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
from ccg_contracts.action_space import ActionSpace
from ccg_contracts.data_spec import DataSpec
from ccg_contracts.policy import (
    ModelConfig,
    load_policy_config,
    parse_compiled_cache_settings,
    resolve_policy_cache_dir,
    resolve_policy_checkpoint_path,
    resolve_policy_device,
    resolve_policy_model,
    resolve_policy_output_dir,
    validate_policy_model_variant,
)
from ccg_contracts.precision import normalize_model_precision
from ccg_data.cache.scene_source import find_prepared_scene_source
from ccg_kernels.pytorch.serialization import read_checkpoint_metadata
from ccg_models.input_contract import ModelInputContract
from ccg_models_export.config import (
    resolve_onnx_package_path,
    resolve_ort_provider,
)

AUTOREGRESSIVE_REPLAY_BACKEND_ENV = "AUTOREGRESSIVE_REPLAY_BACKEND"
AUTOREGRESSIVE_REPLAY_CHECKPOINT_ENV = "AUTOREGRESSIVE_REPLAY_CHECKPOINT"
AUTOREGRESSIVE_REPLAY_OUTPUT_ENV = "AUTOREGRESSIVE_REPLAY_OUTPUT"
AUTOREGRESSIVE_REPLAY_SCENE_JSON_ENV = "AUTOREGRESSIVE_REPLAY_SCENE_JSON"
AUTOREGRESSIVE_REPLAY_SCENE_MODE_ENV = "AUTOREGRESSIVE_REPLAY_SCENE_MODE"
AUTOREGRESSIVE_REPLAY_SCENE_SAMPLE_ENV = "AUTOREGRESSIVE_REPLAY_SCENE_SAMPLE"
AUTOREGRESSIVE_REPLAY_MAX_STEPS_ENV = "AUTOREGRESSIVE_REPLAY_MAX_STEPS"
AUTOREGRESSIVE_REPLAY_MAX_GCDS_ENV = "AUTOREGRESSIVE_REPLAY_MAX_GCDS"
AUTOREGRESSIVE_REPLAY_TOP_K_ENV = "AUTOREGRESSIVE_REPLAY_TOP_K"
AUTOREGRESSIVE_REPLAY_TOP_P_ENV = "AUTOREGRESSIVE_REPLAY_TOP_P"
AUTOREGRESSIVE_REPLAY_TEMPERATURE_ENV = "AUTOREGRESSIVE_REPLAY_TEMPERATURE"
AUTOREGRESSIVE_REPLAY_DEVICE_ENV = "AUTOREGRESSIVE_REPLAY_DEVICE"
AUTOREGRESSIVE_REPLAY_INITIAL_ACTION_ENV = "AUTOREGRESSIVE_REPLAY_INITIAL_ACTION"
AUTOREGRESSIVE_REPLAY_INITIAL_TIME_ENV = "AUTOREGRESSIVE_REPLAY_INITIAL_TIME"
AUTOREGRESSIVE_REPLAY_BASE_GCD_ENV = "AUTOREGRESSIVE_REPLAY_BASE_GCD"
AUTOREGRESSIVE_REPLAY_USE_KV_CACHE_ENV = "AUTOREGRESSIVE_REPLAY_USE_KV_CACHE"


@dataclass(frozen=True)
class AutoregressiveReplayConfig:
    """一次自回归回放运行所需的固定参数。"""

    checkpoint_path: Path | None
    output_path: Path
    scene_json_path: Path
    cache_dir: Path
    model_context_capacity: int
    cache_shard_size: int
    cache_max_shards: int
    scene_mode: str = "cache"
    scene_sample_index: int = 0
    # 普通回放仍可使用动作上限；GRPO 传 None，改由时间边界终止。
    max_steps: int | None = 100
    max_gcds: int | None = None
    max_duration_seconds: float | None = None
    # 从 raw scene 的 fights 元数据解析出的绝对战斗结束时刻（秒）。
    scene_duration_seconds: float | None = None
    top_k: int = 8
    top_p: float = 1.0
    temperature: float = 0.0
    # 仅用于显式消融；未设置时完全由共享 token 预算决定窗口。
    max_history: int | None = None
    device: str = "cuda"
    job_tag: str | None = None
    model_variant: str | None = None
    initial_action: str | None = "fire_iii"
    initial_time_seconds: float | None = None
    base_gcd: float | None = None
    use_kv_cache: bool = True
    backend: str = "pytorch"
    onnx_package_path: Path | None = None
    ort_provider: str = ORT_PROVIDER_CUDA
    policy_precision: str | None = None

    def __post_init__(self) -> None:
        if type(self.model_context_capacity) is not int or self.model_context_capacity < 1:
            raise ValueError("autoregressive replay model_context_capacity must be a positive integer")
        if self.max_history is not None and type(self.max_history) is not int:
            raise ValueError("autoregressive replay max_history must be an integer")
        if self.max_history is not None and self.max_history < 0:
            raise ValueError(f"autoregressive replay max_history must be >= 0, got {self.max_history}")


def load_replay_config(
    *,
    checkpoint: Path | None = None,
    backend: str | None = None,
    onnx_package: Path | None = None,
    ort_provider: str | None = None,
    output: Path | None = None,
    scene_json: Path | None = None,
    scene_mode: str | None = None,
    scene_sample_index: int | None = None,
    max_steps: int | None = None,
    max_gcds: int | None = None,
    top_k: int | None = None,
    top_p: float | None = None,
    temperature: float | None = None,
    max_history: int | None = None,
    device: str | None = None,
    use_kv_cache: bool | None = None,
    policy_precision: str | None = None,
) -> AutoregressiveReplayConfig:
    """从命令行覆盖和根目录 `.env` 合并回放配置。"""
    # backend 决定后续走 checkpoint 还是 ONNX manifest，必须先加载根目录
    # `.env` 再解析；否则无参数 CLI 会在 dotenv 尚未加载时错误回退到 PyTorch。
    load_root_dotenv()
    backend_name = _backend_name(
        backend or os.environ.get(AUTOREGRESSIVE_REPLAY_BACKEND_ENV, "pytorch")
    )
    model_config_path, job_tag, model_variant = resolve_policy_model()
    source_config = load_policy_config(model_config_path)
    training_raw = source_config.get("training", {}) or {}
    if not isinstance(training_raw, dict):
        raise TypeError("training config section must be a mapping")
    raw_root = resolve_project_path(
        source_config.get("raw_data_dir", ""),
    )
    output_dir = resolve_policy_output_dir(source_config)
    cache_shard_size, cache_max_shards = parse_compiled_cache_settings(training_raw)
    if backend_name == "onnxruntime":
        onnx_package_path = resolve_onnx_package_path(
            explicit=onnx_package,
            checkpoint_path=None if onnx_package is not None else _resolve_checkpoint(output_dir, checkpoint),
        )
        onnx_job, onnx_variant, model_context_capacity, input_payload = _load_onnx_metadata(onnx_package_path)
        if onnx_job != job_tag:
            raise ValueError(f"ONNX job_tag {onnx_job!r} does not match training model config job {job_tag!r}")
        if onnx_variant != model_variant:
            raise ValueError(
                f"ONNX model_variant {onnx_variant!r} does not match training model variant {model_variant!r}"
            )
        input_contract = ModelInputContract.from_dict(input_payload) if input_payload is not None else None
        checkpoint_path = None
    else:
        onnx_package_path = None
        checkpoint_path = _resolve_checkpoint(output_dir, checkpoint)
        checkpoint_payload = read_checkpoint_metadata(checkpoint_path)
        if not isinstance(checkpoint_payload.get("data_spec"), dict):
            raise TypeError(f"checkpoint missing data_spec: {checkpoint_path}")
        input_contract = ModelInputContract.from_checkpoint(checkpoint_payload)
        checkpoint_job_tag = checkpoint_payload.get("job_tag") or checkpoint_payload[
            "data_spec"
        ].get("job_tag")
        checkpoint_job_tag = optional_text(checkpoint_job_tag)
        validate_policy_model_variant(
            checkpoint_payload,
            model_variant,
            artifact_name="checkpoint",
        )
        # PT 与实际 backend 共用 checkpoint 的严格模型配置，不能借本机 YAML 补容量。
        model_context_capacity = ModelConfig.from_saved(checkpoint_payload.get("model_config")).context_capacity
        if checkpoint_job_tag and checkpoint_job_tag != job_tag:
            raise ValueError(
                f"checkpoint job_tag {checkpoint_job_tag!r} does not match configured "
                f"job_tag {job_tag!r}"
            )

    cache_dir = resolve_policy_cache_dir(job_tag)
    resolved_scene_json = _resolve_scene_json(
        scene_json, raw_root=raw_root, cache_dir=cache_dir,
        job_tag=job_tag, cache_shard_size=cache_shard_size,
        input_contract=input_contract,
    )
    resolved_scene_mode = (
        scene_mode
        or os.environ.get(AUTOREGRESSIVE_REPLAY_SCENE_MODE_ENV, "cache")
    ).strip().lower()
    if resolved_scene_mode not in {"cache", "empty"}:
        raise ValueError(
            f"{AUTOREGRESSIVE_REPLAY_SCENE_MODE_ENV} must be cache or empty, "
            f"got {resolved_scene_mode!r}"
        )
    policy_precision = optional_text(policy_precision)
    result = AutoregressiveReplayConfig(
        checkpoint_path=checkpoint_path,
        output_path=resolve_env_path(
            AUTOREGRESSIVE_REPLAY_OUTPUT_ENV,
            explicit=output,
            default="artifacts/autoregressive_rollout.md",
        ),
        scene_json_path=resolved_scene_json,
        cache_dir=cache_dir,
        model_context_capacity=model_context_capacity,
        cache_shard_size=cache_shard_size,
        cache_max_shards=cache_max_shards,
        scene_mode=resolved_scene_mode,
        scene_sample_index=resolve_env_int(
            AUTOREGRESSIVE_REPLAY_SCENE_SAMPLE_ENV,
            explicit=scene_sample_index, default=0, minimum=0,
        ),
        max_steps=resolve_env_int(AUTOREGRESSIVE_REPLAY_MAX_STEPS_ENV, explicit=max_steps, default=100),
        max_gcds=resolve_env_int(AUTOREGRESSIVE_REPLAY_MAX_GCDS_ENV, explicit=max_gcds),
        top_k=resolve_env_int(AUTOREGRESSIVE_REPLAY_TOP_K_ENV, explicit=top_k, default=8),
        top_p=resolve_env_float(AUTOREGRESSIVE_REPLAY_TOP_P_ENV, explicit=top_p, default=1.0),
        temperature=resolve_env_float(
            AUTOREGRESSIVE_REPLAY_TEMPERATURE_ENV,
            explicit=temperature, default=0.0, nonnegative=True,
        ),
        max_history=max_history,
        device=(
            "cpu"
            if backend_name == "onnxruntime"
            else (
                device
                or os.environ.get(AUTOREGRESSIVE_REPLAY_DEVICE_ENV)
                or resolve_policy_device()
            ).strip().lower()
        ),
        job_tag=job_tag,
        model_variant=model_variant,
        initial_action=optional_text(
            os.environ.get(AUTOREGRESSIVE_REPLAY_INITIAL_ACTION_ENV, "fire_iii")
        ),
        initial_time_seconds=resolve_env_float(AUTOREGRESSIVE_REPLAY_INITIAL_TIME_ENV),
        base_gcd=resolve_env_float(AUTOREGRESSIVE_REPLAY_BASE_GCD_ENV),
        use_kv_cache=resolve_env_bool(
            AUTOREGRESSIVE_REPLAY_USE_KV_CACHE_ENV,
            explicit=use_kv_cache, default=backend_name == "pytorch",
        ),
        backend=backend_name,
        onnx_package_path=onnx_package_path,
        ort_provider=resolve_ort_provider(ort_provider),
        policy_precision=(
            normalize_model_precision(policy_precision, field_name="policy precision")
            if policy_precision is not None else None
        ),
    )
    if not 0 < result.top_p <= 1:
        raise ValueError(f"{AUTOREGRESSIVE_REPLAY_TOP_P_ENV} must be > 0 and <= 1, got {result.top_p}")
    if result.initial_time_seconds is not None and result.initial_time_seconds > 0:
        raise ValueError(f"{AUTOREGRESSIVE_REPLAY_INITIAL_TIME_ENV} must be <= 0, got {result.initial_time_seconds}")
    if result.base_gcd is not None and result.base_gcd <= 0:
        raise ValueError(f"{AUTOREGRESSIVE_REPLAY_BASE_GCD_ENV} must be > 0, got {result.base_gcd}")
    if result.device not in {"cuda", "cpu"}:
        raise ValueError(
            f"{AUTOREGRESSIVE_REPLAY_DEVICE_ENV} must be cuda or cpu, got {result.device!r}"
        )
    if result.backend == "onnxruntime" and result.use_kv_cache:
        raise ValueError("ONNX Runtime replay v1 requires KV cache to be disabled")
    if result.backend == "onnxruntime" and result.policy_precision is not None:
        raise ValueError(
            "PyTorch policy precision override is unavailable for ONNX Runtime replay; "
            "the manifest precision is authoritative"
        )
    return result


def _backend_name(value: object) -> str:
    normalized = str(value).strip().lower()
    aliases = {"pytorch": "pytorch", "torch": "pytorch", "onnxruntime": "onnxruntime", "ort": "onnxruntime"}
    result = aliases.get(normalized)
    if result is None:
        raise ValueError(
            f"{AUTOREGRESSIVE_REPLAY_BACKEND_ENV} must be pytorch or onnxruntime, "
            f"got {value!r}"
        )
    return result


def _load_onnx_metadata(package_path: Path) -> tuple[str, str, int, Mapping[str, object] | None]:
    """读取路由字段和场景筛选契约；backend 建 session 前执行完整 manifest 验证。"""
    model_file = package_path.is_file()
    manifest_path = (package_path.parent if model_file else package_path) / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"ONNX deployment manifest not found: {package_path}")
    payload = read_json(manifest_path)
    try:
        contract = payload["contract"]
        model = payload["model"]
        filename = model["filename"] if model_file else None
        metadata = (
            str(contract["job_tag"]),
            str(model["model_variant"]),
            int(contract["capacity"]["context_capacity"]),
            contract.get("model_input_contract"),
        )
    except KeyError as exc:
        missing = str(exc.args[0]) if exc.args else "?"
        if missing != "model_variant":
            raise ValueError(
                f"ONNX manifest is missing replay routing field {missing!r}"
            ) from exc
        raise ValueError(
            "ONNX manifest is missing model_variant; re-export the package"
        ) from exc
    except (TypeError, ValueError) as exc:
        raise ValueError("ONNX manifest is missing replay routing fields") from exc
    if model_file and package_path.name != filename:
        raise ValueError(f"configured ONNX model differs from manifest: {package_path}")
    return metadata


def _resolve_checkpoint(output_dir: Path, explicit: Path | None) -> Path:
    path = resolve_env_path(
        AUTOREGRESSIVE_REPLAY_CHECKPOINT_ENV, explicit=explicit,
    )
    if path is None:
        path = resolve_policy_checkpoint_path(output_dir)
    if not path.is_file():
        raise FileNotFoundError(f"autoregressive checkpoint not found: {path}")
    return path


def _resolve_scene_json(
    explicit: Path | None, *, raw_root: Path, cache_dir: Path,
    job_tag: str, cache_shard_size: int,
    input_contract: ModelInputContract | None,
) -> Path:
    path = resolve_env_path(
        AUTOREGRESSIVE_REPLAY_SCENE_JSON_ENV, explicit=explicit,
    )
    if path is None:
        # 与实际回放使用同一份模型契约，不从当前 YAML 重建归一化或动作空间。
        if input_contract is None:
            raise TypeError("missing model input contract for scene selection")
        path = find_prepared_scene_source(
            raw_root, cache_dir=cache_dir, job_tag=job_tag,
            cache_shard_size=cache_shard_size,
            normalizer=input_contract.create_normalizer(),
            expected_skill_vocab=input_contract.create_skill_vocab(),
            expected_action_space=ActionSpace.from_data_spec(DataSpec.from_dict(input_contract.data_spec)),
        )
    if not is_brotli_json(path) or not path.is_file():
        raise FileNotFoundError(f"autoregressive scene raw JSON not found: {path}")
    return path
