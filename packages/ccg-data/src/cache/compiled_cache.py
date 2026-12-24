"""最终 compiled cache 的 manifest、分片编解码和签名工具。"""

from __future__ import annotations

import hashlib
import logging
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import accumulate, pairwise
from pathlib import Path

from ccg_config.versions import (
    CACHE_FORMAT,
    COLUMN_SHARD_LAYOUT,
    CONVERSION_VERSION,
    is_compiled_cache,
)
from ccg_contracts.action_space import ActionSpace
from ccg_contracts.context_fields import (
    CURRENT_STATE_RAW_FIELDS,
    HISTORY_BANK_FIELDS,
    HISTORY_BANK_METADATA_NAMES,
    STATE_BANK_FIELDS,
    tensor_dimensions,
)
from ccg_contracts.data_spec import DataSpec
from ccg_contracts.schema import (
    SceneWindowSchema,
    StateFeatureGroup,
    TrainingSchema,
    read_history_markers,
)
from ccg_contracts.skill_vocab import SkillVocab
from ccg_kernels.pytorch.serialization import safe_torch_load
from ccg_runtime.data.layout import map_dataset_output_path

from ..encoding.normalizer import Normalizer

logger = logging.getLogger(__name__)

# 已有清单将这三个类的原始全名写入了 pickle，新清单只保存字典。
MANIFEST_SCHEMA_GLOBALS = tuple(
    (cls, f"common.policy.data.schema.{cls.__name__}")
    for cls in (SceneWindowSchema, StateFeatureGroup, TrainingSchema)
)
DEFAULT_CACHE_SHARD_SIZE = 512
DEFAULT_CACHE_MAX_SHARDS = 8
_TENSOR_COLUMNS = ("action_values", "action_legal_mask", *(field.name for field in CURRENT_STATE_RAW_FIELDS))
_SCALAR_COLUMNS = ("history_end", "history_length", "label_index", "label_action_key", "raw_event_index")


def _pack_scalars(rows, names):
    from ccg_kernels.pytorch.backend import torch

    """纯数值列按 Python 原始精度保存，含 None 的列保留每行的原始类型。"""
    columns = {}
    for name in names:
        values = [row[name] for row in rows]
        if all(type(value) is int for value in values):
            values = torch.tensor(values, dtype=torch.int64)
        elif all(type(value) is float for value in values):
            values = torch.tensor(values, dtype=torch.float64)
        columns[name] = values
    return columns


def pack_compiled_shard(samples: list[dict[str, object]], *, shard_index: int) -> dict[str, object]:
    """把一片样本写成连续列，避免逐行序列化大量张量视图。"""
    if not samples:
        raise ValueError("compiled cache sample batches must not be empty")
    expected = {*_TENSOR_COLUMNS, *_SCALAR_COLUMNS, "action_keys", "metadata", "scene_vectors",
                "scene_types", "quality_labels", "quality_label_levels"}
    if any(sample.keys() != expected for sample in samples):
        raise ValueError("compiled sample fields do not match the column layout")
    from ccg_kernels.pytorch.backend import torch

    first = samples[0]
    keys = first["action_keys"]
    metadata = [sample["metadata"] for sample in samples]
    if any(sample["action_keys"] != keys for sample in samples):
        raise ValueError("compiled sample output action order mismatch")
    if any(row.keys() != metadata[0].keys() for row in metadata):
        raise ValueError("compiled metadata fields must agree within a shard")
    for name in (*_TENSOR_COLUMNS, "scene_vectors", "scene_types", "quality_label_levels"):
        if any(sample[name].dtype != first[name].dtype for sample in samples):
            raise ValueError(f"compiled sample {name} has mixed dtypes")
    levels = [sample["quality_label_levels"] for sample in samples]
    payload = {
        "cache_format": CACHE_FORMAT,
        "shard_layout": COLUMN_SHARD_LAYOUT,
        "shard_index": shard_index,
        "action_keys": keys,
        "columns": {name: torch.stack([sample[name] for sample in samples]) for name in _TENSOR_COLUMNS},
        "fields": _pack_scalars(samples, _SCALAR_COLUMNS),
        "metadata": _pack_scalars(metadata, metadata[0]),
        "quality_labels": {i: row["quality_labels"] for i, row in enumerate(samples) if row["quality_labels"]},
        "quality_label_levels": torch.cat(levels),
        "quality_offsets": list(accumulate((value.numel() for value in levels), initial=0)),
    }
    scenes = [sample["scene_vectors"] for sample in samples]
    types = [sample["scene_types"] for sample in samples]
    if any(values.shape[:1] != ids.shape for values, ids in zip(scenes, types, strict=True)):
        raise ValueError("compiled sample scene_types shape or dtype mismatch")
    # 按位比较保留带符号零。复制单份场景，避免保存首行视图所属的整片 storage。
    reference = scenes[0].contiguous().view(torch.uint8)
    if all(torch.equal(values.contiguous().view(torch.uint8), reference) and torch.equal(ids, types[0])
           for values, ids in zip(scenes, types, strict=True)):
        payload.update(scene_vectors=scenes[0].clone(), scene_types=types[0].clone())
    else:
        payload.update(scene_rows=torch.cat(scenes), scene_types=torch.cat(types),
                       scene_offsets=list(accumulate(map(len, scenes), initial=0)))
    return payload


def _column_lengths(offsets, count, total):
    if (not isinstance(offsets, list) or len(offsets) != count + 1
            or any(type(value) is not int for value in offsets)
            or offsets[0] != 0 or offsets[-1] != total or any(a > b for a, b in pairwise(offsets))):
        raise ValueError("invalid compiled shard column offsets")
    return [b - a for a, b in pairwise(offsets)]


def _scalar_columns(columns, count):
    from ccg_kernels.pytorch.backend import torch

    if not isinstance(columns, dict) or not columns:
        raise ValueError("missing compiled shard scalar columns")
    result = {}
    for name, values in columns.items():
        if isinstance(values, torch.Tensor) and values.ndim == 1 and values.dtype in (torch.int64, torch.float64):
            values = values.tolist()
        if not isinstance(values, list) or len(values) != count:
            raise ValueError(f"invalid compiled shard column: {name}")
        result[name] = values
    return result


@dataclass
class _CompiledShard:
    """监督行共用列式状态存储，只为实际需要编码的位置还原完整输入。"""

    decisions: list[dict[str, object]]
    inputs: dict[str, object]

    def __getitem__(self, index: int):
        row = self.decisions[index]
        if not self.inputs:
            return row
        return {**row, **{key: values[index] for key, values in self.inputs.items()}}


class CompiledShardCache:
    """跨所有 raw source 共享的有限 shard LRU。"""

    def __init__(self, max_shards: int = DEFAULT_CACHE_MAX_SHARDS):
        if max_shards < 1:
            raise ValueError("max_shards must be >= 1")
        self.max_shards = int(max_shards)
        self._items: OrderedDict[tuple[object, int], _CompiledShard] = OrderedDict()
        from threading import RLock
        self._lock = RLock()

    def get(
        self,
        key: tuple[object, int],
        loader: Callable[[], _CompiledShard],
    ) -> _CompiledShard:
        with self._lock:
            cached = self._items.get(key)
            if cached is not None:
                self._items.move_to_end(key)
                return cached
            loaded = loader()
            self._items[key] = loaded
            self._items.move_to_end(key)
            while len(self._items) > self.max_shards:
                self._items.popitem(last=False)
            return loaded

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def __getstate__(self):
        # Windows DataLoader spawn 不传递线程锁，子进程重建自己的锁。
        with self._lock:
            return {"max_shards": self.max_shards, "_items": self._items.copy()}

    def __setstate__(self, state):
        from threading import RLock
        self.__dict__.update(state)
        self._lock = RLock()


class CompiledCacheReader:
    """只读取 raw JSON 对应的 manifest，并按样本访问 compiled shard。"""

    def __init__(
        self,
        payload: dict[str, object],
        *,
        cache_path: Path,
        shard_cache: CompiledShardCache,
    ):
        if not is_compiled_cache(payload):
            raise ValueError("unsupported compiled cache format")
        self._cache_path = Path(cache_path)
        self._shard_cache = shard_cache
        # 清单可在原路径重建。分片按读取实例隔离，避免命中旧清单留下的同名分片。
        self._shard_cache_id = object()
        schema = payload["schema"]
        self._schema = TrainingSchema.from_dict(asdict(schema) if isinstance(schema, TrainingSchema) else schema)
        self._job_tag = str(payload["job_tag"])
        self._fight_id = str(payload.get("fight_id", ""))
        self._num_samples = int(payload["num_samples"])
        if self._num_samples < 0:
            raise ValueError("compiled cache num_samples must be >= 0")
        self._num_actions = int(payload["num_actions"])
        self._skill_feature_names = tuple(payload["skill_feature_names"])
        if "time_seconds" in self._skill_feature_names:
            raise ValueError("compiled cache contains removed skill time_seconds feature")
        self._action_keys = tuple(payload["action_keys"])
        self._action_to_vocab_id = tuple(int(value) for value in payload["action_to_vocab_id"])
        self._action_is_gcd = tuple(payload["action_is_gcd"])
        self._state_layout = self.schema.state_layout(self._action_keys)
        self._request_time_index = self._state_layout.request_time_index
        self._data_spec = DataSpec(
            job_tag=self._job_tag, num_actions=self._num_actions,
            state_dim=self._state_layout.state_dim, base_state_dim=self._state_layout.base_state_dim,
            scene_dim=self.schema.scene_feature_dim(), skill_feature_dim=len(self._skill_feature_names),
            num_scene_types=len(self.schema.scene_windows), action_keys=self._action_keys,
            skill_feature_names=self._skill_feature_names, action_to_vocab_id=self._action_to_vocab_id,
            action_is_gcd=self._action_is_gcd,
        )
        self._state_layout.assert_matches_data_spec(self._data_spec)
        self._vocab_signature = tuple(payload.get("vocab_signature", ()))
        self._shard_size = int(payload["shard_size"])
        self._history_bank_id = str(
            payload.get("history_bank_id", self._cache_path.resolve())
        )
        history_bank = payload["history_bank"]
        if not isinstance(history_bank, dict):
            raise TypeError("compiled cache history_bank must be a mapping")
        required_bank_keys = tuple(field.name for field in HISTORY_BANK_FIELDS) + HISTORY_BANK_METADATA_NAMES
        if any(key not in history_bank for key in required_bank_keys):
            raise ValueError("compiled cache history_bank is missing required fields")
        action_keys = history_bank["action_keys"]
        if not isinstance(action_keys, (list, tuple)):
            raise TypeError("compiled cache history_bank action_keys must be a list or tuple")
        if not all(isinstance(action_key, str) for action_key in action_keys):
            raise ValueError("compiled cache history_bank action_keys must contain strings")
        bank_size = len(action_keys)
        max_bank_size = max(1, self._num_samples)
        if not 1 <= bank_size <= max_bank_size:
            raise ValueError(
                "compiled cache history_bank size exceeds the sample history bound: "
                f"bank_size={bank_size} max={max_bank_size} "
                f"num_samples={self._num_samples}"
            )
        from ccg_kernels.pytorch.backend import torch
        from ccg_kernels.pytorch.fields import tensor_dtype, validate_tensor

        dimensions = tensor_dimensions(self._data_spec, bank=bank_size)
        for spec in HISTORY_BANK_FIELDS:
            key = spec.name
            field = history_bank[key]
            if not isinstance(field, torch.Tensor) or field.ndim < 1:
                raise ValueError(
                    f"compiled cache history_bank field must be a tensor: {key}"
                )
            if field.shape[spec.sequence_axis] != bank_size:
                raise ValueError(f"compiled cache history_bank field length mismatch: {key}")
            if key == "skill_features":
                # 旧低精度技能 bank 交给上层重编译，不能在读取时转型掩盖精度损失。
                validate_tensor(spec, field, dimensions, stage="cache")
        for spec in STATE_BANK_FIELDS:
            key = spec.name
            value = history_bank[key]
            dtype = tensor_dtype(spec)
            validate_tensor(spec, value, dimensions, stage="cache")
            if dtype == torch.float32 and not bool(torch.isfinite(value).all()):
                raise ValueError(f"compiled cache history_bank {key} must be finite")
            if bool(value[0].any()):
                raise ValueError(f"compiled cache history_bank sentinel {key} must be zero")
        if bool(history_bank["state_null_mask"][1:, self._request_time_index].any()):
            raise ValueError("compiled cache history_bank request_state.time_seconds must be known")
        if action_keys[0] != "":
            raise ValueError("compiled cache history_bank must start with an empty sentinel row")
        self._history_bank = history_bank
        self._shard_paths = tuple(
            self._cache_path.parent / str(relative_path)
            for relative_path in payload["shard_files"]
        )
        self._history_markers = read_history_markers(
            payload["history_markers"], num_samples=self._num_samples,
        )

    @property
    def schema(self):
        return self._schema

    @property
    def job_tag(self) -> str:
        return self._job_tag

    @property
    def fight_id(self) -> str:
        return self._fight_id

    @property
    def num_samples(self) -> int:
        return self._num_samples

    @property
    def num_actions(self) -> int:
        return self._num_actions

    @property
    def action_keys(self) -> tuple[str, ...]:
        return self._action_keys

    @property
    def action_to_vocab_id(self) -> tuple[int, ...]:
        return self._action_to_vocab_id

    @property
    def action_is_gcd(self) -> tuple[bool, ...]:
        return self._action_is_gcd

    @property
    def shard_size(self) -> int:
        return self._shard_size

    @property
    def shard_paths(self) -> tuple[Path, ...]:
        """返回 manifest 引用的分片，供调用方监测文件失效。"""
        return self._shard_paths

    @property
    def skill_feature_names(self) -> tuple[str, ...]:
        return self._skill_feature_names

    @property
    def vocab_signature(self) -> tuple[tuple[int, int], ...]:
        return self._vocab_signature

    @property
    def history_bank(self) -> dict[str, object]:
        """返回 source 级历史 bank；调用方只读，不得原地修改其 tensor。"""
        return self._history_bank

    @property
    def history_bank_id(self) -> str:
        """返回 source bank 的稳定身份标识，供 batch 合并去重。"""
        return self._history_bank_id

    def step_metadata(self, sample_idx: int) -> dict[str, object]:
        sample = self.sample(sample_idx)
        metadata = sample.get("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}
        return {
            "fight_id": self.fight_id,
            "job_tag": self.job_tag,
            "step": int(metadata.get("step", 0)),
            "source_step": int(metadata.get("source_step", metadata.get("step", 0))),
            "time_offset": float(metadata.get("time_offset", 0.0)),
            "percentile": metadata.get("percentile"),
            "percentile_bucket": metadata.get("percentile_bucket"),
            "quality_label_status": metadata.get("quality_label_status", "unannotated"),
        }

    def history_markers(self, sample_idx: int, *, sample=None) -> tuple[dict[str, object], ...]:
        """按首次可见样本返回标记前缀，不能从相同技能历史长度推断可见性。"""
        if sample is None:
            sample = self.sample(sample_idx)
        elif not 0 <= sample_idx < self._num_samples:
            raise IndexError(f"compiled sample index out of range: {sample_idx}")
        markers = tuple(dict(marker) for marker in self._history_markers if marker["step"] <= sample_idx + 1)
        if markers and (sample.get("metadata", {}).get("step") != sample_idx + 1
                        or markers[-1]["after_history_length"] > sample["history_end"] - 1):
            raise ValueError("history marker must reference the sample history prefix")
        return markers

    def scene_tokens(self, sample_idx: int, *, float_dtype, int_dtype):
        from ccg_kernels.pytorch.backend import torch

        sample = self.sample(sample_idx)
        return (
            torch.as_tensor(sample["scene_vectors"], dtype=float_dtype),
            torch.as_tensor(sample["scene_types"], dtype=int_dtype),
        )

    def sample(self, sample_idx: int) -> dict[str, object]:
        if not 0 <= sample_idx < self._num_samples:
            raise IndexError(f"compiled sample index out of range: {sample_idx}")
        shard_index, offset = divmod(sample_idx, self._shard_size)
        return self._get_shard(shard_index)[offset]

    def future_labels(self, sample_idx: int, depth: int) -> list[int]:
        """按本场决策顺序取后续动作，死亡标记首次可见的决策属于下一段。"""
        start = sample_idx + 1
        stop = min(start + depth, self._num_samples)
        for marker in self._history_markers:
            if marker["step"] > start:
                stop = min(stop, marker["step"] - 1)
                break
        labels = [self.sample(i)["label_index"] for i in range(start, stop)]
        return labels + [-100] * (depth - len(labels))

    def samples(self, sample_indices: Sequence[int]) -> list[dict[str, object]]:
        if not sample_indices:
            return []

        offsets: list[tuple[int, int]] = []
        shard_indices: set[int] = set()
        for sample_idx in sample_indices:
            if not 0 <= sample_idx < self._num_samples:
                raise IndexError(f"compiled sample index out of range: {sample_idx}")
            shard_index, offset = divmod(sample_idx, self._shard_size)
            offsets.append((shard_index, offset))
            shard_indices.add(shard_index)

        loaded_shards = {
            shard_index: self._get_shard(shard_index)
            for shard_index in shard_indices
        }
        return [loaded_shards[shard_index][offset] for shard_index, offset in offsets]

    def decision_rows(self, start: int, stop: int) -> list[dict[str, object]]:
        """读取同片连续决策的监督字段，不还原中间位置的输入张量。"""
        shard_index, offset = divmod(start, self._shard_size)
        if not 0 <= start < stop <= min(self.num_samples, (shard_index + 1) * self._shard_size):
            raise ValueError("supervision window must stay within one shard")
        return self._get_shard(shard_index).decisions[offset:offset + stop - start]

    def has_aligned_history(self, shard_index: int) -> bool:
        """整列检查常规连续历史；排队、逐行场景或死亡边界交由逐决策规划。"""
        shard = self._get_shard(shard_index)
        inputs, rows = shard.inputs, shard.decisions
        if self._history_markers or not inputs or isinstance(inputs["scene_types"], tuple):
            return False
        if any(not inputs[key][1:].equal(inputs[key][:-1]) for key in ("scene_types", "scene_vectors")):
            return False
        start = shard_index * self._shard_size + 1
        stop = start + len(rows) - 1
        if any(row["history_end"] != step or row["history_length"] != step - 1
               or row["metadata"]["step"] != step for step, row in enumerate(rows, start)):
            return False
        if any(self._history_bank["action_keys"][i] != row["label_action_key"]
               for i, row in enumerate(rows[:-1], start)):
            return False
        return all(inputs["current_" + f.name][:-1].equal(self._history_bank[f.name][start:stop])
                   for f in STATE_BANK_FIELDS)

    def _get_shard(self, shard_index: int) -> _CompiledShard:
        return self._shard_cache.get(
            (self._shard_cache_id, shard_index),
            lambda shard_index=shard_index: self._load_shard(shard_index),
        )

    def _load_shard(self, shard_index: int) -> _CompiledShard:
        shard_path = self._shard_paths[shard_index]
        payload = safe_torch_load(shard_path, mmap=True)
        return self._decode_shard(payload, shard_index)

    def decode_shard(self, payload, shard_index: int) -> list[dict[str, object]]:
        return list(self._decode_shard(payload, shard_index))

    def _decode_shard(self, payload, shard_index: int) -> _CompiledShard:
        """在读取边界校验两种分片布局，向调用方保持相同的逐样本接口。"""
        if not is_compiled_cache(payload):
            raise ValueError("invalid compiled cache shard")
        count = min(self._shard_size, self._num_samples - shard_index * self._shard_size)
        if shard_index < 0 or count <= 0:
            raise ValueError("compiled cache shard index out of range")
        if "shard_layout" in payload:
            if payload["shard_layout"] != COLUMN_SHARD_LAYOUT or payload.get("shard_index") != shard_index:
                raise ValueError("invalid compiled cache shard layout or index")
            shard = self._decode_columns(payload, count)
        else:
            shard = _CompiledShard(self._decode_rows(payload, count), {})
        for sample in shard.decisions:
            end, length = sample.get("history_end"), sample.get("history_length")
            if type(end) is not int or type(length) is not int or not 1 <= end <= len(self._history_bank["action_keys"]) or not 0 <= length <= end - 1:
                raise ValueError("compiled sample must reference the complete history bank")
            index = sample.get("label_index")
            if type(index) is not int or not 0 <= index < self.num_actions or sample.get("label_action_key") != self.action_keys[index]:
                raise ValueError("compiled sample label must match its fixed output action index")
        return shard

    def _validate_scene(self, scene, types):
        from ccg_kernels.pytorch.backend import torch

        if not isinstance(scene, torch.Tensor) or scene.ndim != 2 or scene.shape[-1] != self._data_spec.scene_dim or scene.dtype != torch.float32 or not bool(torch.isfinite(scene).all()):
            raise ValueError("compiled sample scene_vectors must be raw finite FP32 values")
        if not isinstance(types, torch.Tensor) or types.shape != (scene.shape[0],) or types.dtype not in (torch.int32, torch.int64):
            raise ValueError("compiled sample scene_types shape or dtype mismatch")

    def _validate_tensors(self, columns, *, count=None):
        from ccg_kernels.pytorch.backend import torch
        from ccg_kernels.pytorch.fields import validate_tensor

        dimensions = tensor_dimensions(self._data_spec, batch=count)
        for spec in CURRENT_STATE_RAW_FIELDS:
            value = columns.get(spec.name)
            validate_tensor(spec, value, dimensions, stage="cache" if count is None else "raw")
            if spec.dtype == "float32" and not bool(torch.isfinite(value).all()):
                raise ValueError(f"compiled sample {spec.name} must have dtype {torch.float32} and finite values")
        if bool(columns["current_state_null_mask"][..., self._request_time_index].any()):
            raise ValueError("compiled sample request_state.time_seconds must be known")
        shape = (self.num_actions,) if count is None else (count, self.num_actions)
        for key in ("action_values", "action_legal_mask"):
            value = columns.get(key)
            if not isinstance(value, torch.Tensor) or value.shape != shape:
                raise ValueError(f"compiled sample {key} shape mismatch")

    def _decode_rows(self, payload, count):
        samples = payload.get("samples")
        if not isinstance(samples, list):
            raise TypeError("compiled cache shard samples must be a list")
        if len(samples) != count:
            raise ValueError("compiled cache shard sample count mismatch")
        for sample in samples:
            if not isinstance(sample, dict) or tuple(sample.get("action_keys", ())) != self.action_keys:
                raise ValueError("compiled sample output action order mismatch")
            self._validate_tensors(sample)
            self._validate_scene(sample.get("scene_vectors"), sample.get("scene_types"))
        return samples

    def _decode_columns(self, payload, count):
        from ccg_kernels.pytorch.backend import torch

        if tuple(payload.get("action_keys", ())) != self.action_keys:
            raise ValueError("compiled sample output action order mismatch")
        columns = payload.get("columns")
        if not isinstance(columns, dict) or columns.keys() != set(_TENSOR_COLUMNS):
            raise ValueError("invalid compiled shard tensor columns")
        self._validate_tensors(columns, count=count)
        scalars = _scalar_columns(payload.get("fields"), count)
        if not set(_SCALAR_COLUMNS).issubset(scalars):
            raise ValueError("invalid compiled shard sample fields")
        fields = {name: scalars[name] for name in _SCALAR_COLUMNS}
        metadata = _scalar_columns(payload.get("metadata"), count)
        variable = "scene_rows" in payload
        if variable != ("scene_offsets" in payload) or (variable and "scene_vectors" in payload):
            raise ValueError("invalid compiled shard scene layout")
        scene = payload.get("scene_rows" if variable else "scene_vectors")
        types = payload.get("scene_types")
        self._validate_scene(scene, types)
        inputs = {field.name: columns[field.name] for field in CURRENT_STATE_RAW_FIELDS}
        if variable:
            lengths = _column_lengths(payload["scene_offsets"], count, len(scene))
            inputs["scene_vectors"] = scene.split(lengths)
            inputs["scene_types"] = types.split(lengths)
        else:
            # 还原后各行场景必须互不影响，不能向调用方返回共享存储的 expand 视图。
            inputs["scene_vectors"] = scene.repeat(count, 1, 1)
            inputs["scene_types"] = types.repeat(count, 1)
        levels = payload.get("quality_label_levels")
        if (not isinstance(levels, torch.Tensor) or levels.ndim != 1 or levels.dtype not in (torch.int32, torch.int64)
                or bool(((levels < 1) | (levels > 3)).any())):
            raise ValueError("invalid compiled shard quality levels")
        lengths = _column_lengths(payload.get("quality_offsets"), count, levels.numel())
        labels = payload.get("quality_labels")
        if (not isinstance(labels, dict) or any(type(i) is not int or not 0 <= i < count for i in labels)
                or any(not isinstance(value, list) for value in labels.values())
                or any(len(labels.get(i, ())) != size for i, size in enumerate(lengths))):
            raise ValueError("invalid compiled shard quality labels")
        fields["quality_label_levels"] = levels.split(lengths)
        fields["quality_labels"] = [labels.get(i, []) for i in range(count)]
        fields["metadata"] = [dict(zip(metadata, row, strict=True)) for row in zip(*metadata.values(), strict=True)]
        fields.update({key: value.unbind() for key, value in columns.items() if key not in inputs})
        decisions = [dict(zip(fields, row, strict=True), action_keys=list(self.action_keys))
                     for row in zip(*fields.values(), strict=True)]
        return _CompiledShard(decisions, inputs)


def cache_path_for_source(cache_dir: Path, source_path: Path) -> Path:
    """复用数据阶段布局，生成保留副本/区间且不冲突的 manifest 路径。"""
    output_path = map_dataset_output_path(source_path, output_root=cache_dir)
    return output_path.with_name(_cache_filename_for_source(source_path))


def _cache_filename_for_source(source_path: Path) -> str:
    """保留现有缓存文件身份，目录布局不参与编译签名。"""
    source_key = str(source_path.resolve()).lower().encode("utf-8")
    digest = hashlib.sha1(source_key).hexdigest()[:12]
    source_name = source_path.name.removesuffix(".json.br")
    return f"{source_name}.{digest}.compiled.pt"


def load_compiled_cache_for_source(
    source_path: Path,
    *,
    cache_dir: Path,
    normalizer: Normalizer,
    expected_action_space: ActionSpace,
    int_dtype,
    float_dtype,
    shard_size: int = DEFAULT_CACHE_SHARD_SIZE,
    max_shards: int = DEFAULT_CACHE_MAX_SHARDS,
    shard_cache: CompiledShardCache | None = None,
    expected_skill_vocab: SkillVocab | None = None,
    expected_config: dict[str, object] | None = None,
) -> CompiledCacheReader | None:
    """按源文件计算签名并读取缓存，转换预检额外校验配置依赖。"""
    signature = build_cache_signature(
        source_path,
        int_dtype=int_dtype,
        float_dtype=float_dtype,
        normalizer=normalizer,
        shard_size=shard_size,
    )
    return load_compiled_cache(
        cache_path_for_source(cache_dir, source_path),
        signature=signature,
        expected_action_space=expected_action_space,
        expected_skill_vocab=expected_skill_vocab,
        shard_cache=CompiledShardCache(max_shards) if shard_cache is None else shard_cache,
        expected_config=expected_config,
    )


def changed_config_dependencies(
    saved: object, current: Mapping[str, object],
) -> tuple[str, ...]:
    """统一比较缓存签名和生效配置；有序语义由调用方投影成列表。"""
    if not isinstance(saved, Mapping) or any(not isinstance(name, str) for name in saved):
        return tuple(sorted(current))
    return tuple(sorted(
        name for name in saved.keys() | current.keys()
        if name not in saved or name not in current or saved[name] != current[name]
    ))


def build_cache_signature(
    source_path: Path,
    *,
    int_dtype,
    float_dtype,
    normalizer,
    shard_size: int = DEFAULT_CACHE_SHARD_SIZE,
) -> dict[str, object]:
    stat = Path(source_path).stat()
    return {
        "source_size": int(stat.st_size),
        "source_mtime_ns": int(stat.st_mtime_ns),
        "int_dtype": str(int_dtype),
        "float_dtype": str(float_dtype),
        "normalizer": normalizer.cache_signature,
        "shard_size": int(shard_size),
        "source_format": "json_brotli",
        "conversion_version": CONVERSION_VERSION,
    }


def load_compiled_cache(
    cache_path: Path,
    *,
    signature: dict[str, object],
    expected_action_space: ActionSpace,
    shard_cache: CompiledShardCache,
    expected_skill_vocab: SkillVocab | None = None,
    expected_config: dict[str, object] | None = None,
) -> CompiledCacheReader | None:
    """按 raw 签名及调用方的动作、完整技能词表校验 manifest，不读取 YAML。"""
    cache_path = Path(cache_path)
    if not cache_path.is_file():
        return None

    try:
        payload = safe_torch_load(cache_path, mmap=True, safe_globals=MANIFEST_SCHEMA_GLOBALS)
    except MemoryError:
        # 内存不足不能触发缓存重建，必须交由调用方处理。
        raise
    except Exception:
        # 第三方反序列化的异常类型不固定；读取失败仍按缓存未命中处理。
        logger.debug("缓存读取失败，视为未命中：%s", cache_path, exc_info=True)
        return None
    if not is_compiled_cache(payload):
        return None
    if changed_config_dependencies(payload.get("cache_signature"), signature):
        return None
    # 只比较调用方声明的配置内容，公共层不定位或加载任何业务 YAML。
    if expected_config is not None:
        changed = changed_config_dependencies(payload.get("config_dependencies"), expected_config)
        if changed:
            logger.info("缓存配置变化或缺少记录，需要重建 %s: %s", cache_path, ", ".join(changed))
            return None
    job_tag = payload.get("job_tag")
    if not isinstance(job_tag, str) or not job_tag:
        return None
    # 新训练由调用方提供当前配置，离线恢复由调用方提供模型保存的 DataSpec。
    if (tuple(payload.get("action_keys", ())) != expected_action_space.action_keys
            or tuple(payload.get("action_to_vocab_id", ())) != expected_action_space.action_to_vocab_id
            or tuple(payload.get("action_is_gcd", ())) != expected_action_space.action_is_gcd):
        return None
    if expected_skill_vocab is not None:
        try:
            expected_skill_vocab.assert_matches(
                payload.get("vocab_signature", ()), context="compiled cache",
            )
        except (TypeError, ValueError):
            return None
    shard_files = payload.get("shard_files")
    if not isinstance(shard_files, list):
        return None
    if any(not (cache_path.parent / str(path)).is_file() for path in shard_files):
        return None
    try:
        return CompiledCacheReader(
            payload,
            cache_path=cache_path,
            shard_cache=shard_cache,
        )
    # 仅把 manifest 结构解析错误视为缓存损坏；MemoryError 等运行时错误必须继续抛出。
    except (AttributeError, IndexError, KeyError, OverflowError, TypeError, ValueError):
        return None
