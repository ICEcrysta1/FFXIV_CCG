"""工作区当前支持的文件格式和跨包契约版本。"""

from .project import load_schema_config

_schema = load_schema_config()
SIDECAR_CONTRACT_VERSION = int(_schema["contracts"]["sidecar_contract_version"])
CANONICAL_CONTEXT_SCHEMA_VERSION = int(_schema["canonical_output"]["schema_version"])

DOWNLOAD_SCHEMA_VERSION = 2
ACTION_QUALITY_SCHEMA_VERSION = 2
ACTION_QUALITY_BRIDGE_VERSION = 4
FIGHT_DATA_SCHEMA_VERSION = 4
FILE_INVENTORY_VERSION = 1

TRAINING_SOURCE_FORMAT = "raw_training_source_v1"
TRAINING_SAMPLE_SCHEMA_VERSION = 12
# 布局决定分片如何解码，转换语义决定是否需要从日志重建缓存。
CACHE_FORMAT = "raw_json_compiled_samples_v26_skill_state"
COLUMN_SHARD_LAYOUT = "columns_v1"
CONVERSION_VERSION = "raw_json_to_compiled_v29_skill_state_no_mp_ratio"
CACHE_VALIDATOR_VERSION = 2

NORMALIZER_CONTRACT_VERSION = 4
INPUT_CONTRACT_VERSION = 27
FP32_MASTER_FORMAT = "fp32_master_v1"
MUON_ADAMW_FORMAT = "muon_adamw_v1"
GRPO_ROLLOUT_FORMAT = 8
DIAGNOSTICS_SCHEMA_VERSION = 1

DEPLOYMENT_PROFILE_VERSION = 1
CAPACITY_REPORT_VERSION = 1
DEPLOYMENT_CONTRACT_VERSION = 30
DEPLOYMENT_MANIFEST_VERSION = 18
GOLDEN_FORMAT = "deterministic-npz-v2"
RELEASE_REPORT_VERSION = 3
RELEASE_GATE_VERSION = 1


def require_version(value: object, expected: int, name: str, *, hint: str = "") -> None:
    """拒绝非整数版本，避免将小数截断后误接受旧产物。"""
    if value is None:
        raise ValueError(f"missing {name} version")
    if type(value) is not int:
        raise ValueError(f"{name}_version must be an integer")
    if value != expected:
        detail = f" ({hint})" if hint else ""
        raise ValueError(f"unsupported {name} version: {value} != {expected}{detail}")


def is_compiled_cache(payload: object) -> bool:
    return isinstance(payload, dict) and payload.get("cache_format") == CACHE_FORMAT


def require_action_quality_version(analysis: object) -> None:
    if (
        not isinstance(analysis, dict)
        or analysis.get("schema_version") != ACTION_QUALITY_SCHEMA_VERSION
        or analysis.get("bridge_version") != ACTION_QUALITY_BRIDGE_VERSION
    ):
        raise ValueError(
            f"annotated input requires action quality schema version {ACTION_QUALITY_SCHEMA_VERSION}, "
            f"bridge version {ACTION_QUALITY_BRIDGE_VERSION}"
        )
