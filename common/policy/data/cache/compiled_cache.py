"""最终 compiled cache 的 manifest、分片编解码和签名工具。"""

from __future__ import annotations

import hashlib
import logging
import math
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from itertools import accumulate, pairwise
from pathlib import Path

from ccg_runtime.data.layout import map_dataset_output_path
from ccg_runtime.pytorch.dependencies import import_torch
from ccg_runtime.pytorch.serialization import safe_torch_load

from common.context.output import CANONICAL_CONTEXT_SCHEMA_VERSION

from ..contracts.action_space import ActionSpace
from ..contracts.context_fields import (
    CURRENT_STATE_RAW_FIELDS,
    HISTORY_BANK_FIELDS,
    HISTORY_BANK_METADATA_NAMES,
    STATE_BANK_FIELDS,
    tensor_dimensions,
)
from ..contracts.skill_vocab import SkillVocab
from ..contracts.spec import DataSpec
from ..schema import (
    TRAINING_SAMPLE_SCHEMA_VERSION,
    SceneWindowSchema,
    StateFeatureGroup,
    TrainingSchema,
)

logger = logging.getLogger(__name__)

# v15：样本只保存配置无关的动作质量等级代码 1/2/3；旧权重缓存必须重编译。
# v14：样本新增排名区间、标注状态和配置映射后的数值等级权重；旧缓存必须重编译。
# v13：样本增加动作质量标签和原始事件索引；旧缓存没有该监督信息，必须重编译。
# v12：黑魔候选集合移除 retrace、manaward、surecast，compiled cache 的候选布局
# 不再与旧缓存兼容；同时保留 v11 的提前效果结算语义。
# v16：技能和状态 bank 移除累计 GCD 索引、精确战斗剩余时间及冗余 GCD 窗口。
# v17：状态 bank 移除三个调度窗口秒数字段以及全部 GCD 单位时间字段。
# v18：状态 bank 只保留资源 before/after，移除 weave 字段与黑魔残留辅助 Buff。
# v19：固定动作词表和当前请求状态；不保存任何候选输入，旧缓存必须重编译。
# v20：模型历史保存请求时冻结的跨步状态，真实执行统计与状态向量分离。
# v21：技能字段与完整 history bank 移除绝对时间列，状态时间仍保留。
# v22：完整状态保存未归一化 FP32 ABS／DELTA；场景保存原始绝对秒值。
# v23：保存有序状态分组与完整冻结技能表，基础 ABS／DELTA／mask 不扩宽。
# v24：基础状态删除累计直伤/DoT 维度；独立真实执行统计继续保留。
#      同步黑魔绝望最低 MP 800 的执行边界，旧状态 bank 不得复用。
# v25：独立保存死亡标记及其历史/样本边界，不占用技能或状态数值行。
# v26：冻结技能表以 FP32 绝对三元组替代 bool 可用性表。
CACHE_FORMAT = "raw_json_compiled_samples_v26_skill_state"
# v11：C# 状态机把硬读条的服务器效果结算与完整读条锁结束拆开；转换请求时刻
# 仍按统一滑步窗口恢复，日志抖动只由容量一动作队列吸收。旧缓存的效果状态时序不可复用。
# v10：硬读条请求时刻改由 `cast − 实际读条时长 + 0.5 秒滑步窗口` 解析，
# 整场动作与场景事实再统一平移到最早请求为 0；网络抖动由状态机动作队列吸收。
# v9：请求时刻改由 `cast − 实际读条时长` 解析（消除服务器提前结算偏差），
# 场景事实只注入 Boss 可选中/目标数/团辅，移动与停手标量由输出层改写，
# policy 动作改走 record_policy_action。旧缓存的时序与场景语义不可复用。
# YAML 标签准入变化由转换配置依赖检测触发重编译；代码转换语义变化仍需升级版本。
# 模型等级权重只在损失计算时映射，修改权重或注释无需重编译。
# v16：移除编译时模型等级权重依赖，输出稳定等级代码；旧结果不能复用。
# v15：数值权重和来源档位进入 compiled 样本；旧 v14 转换结果不能复用。
# v14：真实技能样本补齐 step/source_step；旧 v13 缓存中的零步号不能复用。
# v17：按新的模型 token 契约重建完整 history bank；读取窗口仍不影响缓存身份。
# v18：按纯秒制时间输入重建完整 history bank，调度窗口不进入模型。
# v19：按精简后的状态 token 契约重建完整 history bank，技能侧继续保留资源消耗。
# v20：当前请求状态和只读合法性/value 直接生成，不进行未来动作预演。
# v21：状态使用上一动作后与当前请求快照；wait 不预演未来，场景按各段自身时间查询。
# v22：真实技能与等待按统一历史写入序号合并，并拒绝不稳定的历史前缀。
# v23：所有技能 token 移除绝对时间，按精简后的字段重建完整 history bank。
# v24：归一化前保留状态原值与差分，窗口与时间尺度只属于模型读取侧。
# v25：使用共享场景执行视图与同刻事实批次，在请求/效果时冻结技能接受能力。
# v26：从完整坐标观测提取移动区间，先按实测 GCD 合并，再剔除短于 GCD 减滑步时间的窗口。
# v27：按无累计威力的模型状态契约重建完整 raw history bank。
#      黑魔绝望最低 MP 改为 800，旧合法性与状态转移结果必须重编译。
# v28：提交死亡/普通与 LB3 复活事实并保存 <dead/> 历史标记；Boss 停手由全队对敌 cast 推导。
#      活动兜底严格晚于死亡，旧规则可能包含同刻伪造的复活，必须重编译。
#      灵极魂不再限于 Boss 不可选中时使用，旧缓存中的冻结技能可用性需要重建。
#      停机左界取 cast、右界优先配对 begincast，旧窗口对应的场景和冻结状态需要重建。
# v29：独立技能状态注册表冻结当前层数及下一层恢复时间，历史技能数值列移除这两项；
#      两段状态快照移除 mp_ratio，旧状态 bank 必须重建。
DEFAULT_CONVERSION_VERSION = "raw_json_to_compiled_v29_skill_state_no_mp_ratio"
# `weights_only=True` 的安全 unpickler 对 protocol 2 支持最稳定；compiled
# cache 的样本数据只需要普通 mapping 和 tensor，不需要更高协议。
CACHE_PICKLE_PROTOCOL = 2
DEFAULT_CACHE_SHARD_SIZE = 512
DEFAULT_CACHE_MAX_SHARDS = 8
# 只改变分片的物理布局，manifest 和样本语义仍使用原缓存契约。
COLUMN_SHARD_LAYOUT = "columns_v1"
_TENSOR_COLUMNS = ("action_values", "action_legal_mask", *(field.name for field in CURRENT_STATE_RAW_FIELDS))
_SCALAR_COLUMNS = ("history_end", "history_length", "label_index", "label_action_key",
                   "label_cast_time_seconds", "raw_event_index")


def _pack_scalars(rows, names, torch):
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
    torch = import_torch()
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
        "fields": _pack_scalars(samples, _SCALAR_COLUMNS, torch),
        "metadata": _pack_scalars(metadata, metadata[0], torch),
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


def _scalar_columns(columns, count, torch):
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


def _read_history_marker_bank(markers, *, num_samples: int) -> tuple[dict[str, object], ...]:
    """只校验离散历史标记；样本和数值历史的关联由各 reader 验证。"""
    if not isinstance(markers, (list, tuple)):
        raise TypeError("history markers must be a list or tuple")
    result = []
    previous_timestamp, previous_step, previous_length = -math.inf, 0, 0
    for marker in markers:
        if not isinstance(marker, dict) or marker.get("token") != "<dead/>":
            raise ValueError("history marker must contain the <dead/> token")
        timestamp = marker.get("timestamp")
        step, length = marker.get("step"), marker.get("after_history_length")
        if (isinstance(timestamp, bool) or not isinstance(timestamp, (int, float))
                or not math.isfinite(timestamp) or timestamp < previous_timestamp):
            raise ValueError("history marker timestamps must be finite and nondecreasing")
        if type(step) is not int or not previous_step <= step <= num_samples or step < 1:
            raise ValueError("history marker steps must be existing nondecreasing sample steps")
        if type(length) is not int or length < previous_length:
            raise ValueError("history marker history lengths must be nonnegative and nondecreasing")
        result.append({"token": "<dead/>", "timestamp": float(timestamp),
                       "after_history_length": length, "step": step})
        previous_timestamp, previous_step, previous_length = timestamp, step, length
    return tuple(result)


class CompiledShardCache:
    """跨所有 raw source 共享的有限 shard LRU。"""

    def __init__(self, max_shards: int = DEFAULT_CACHE_MAX_SHARDS):
        if max_shards < 1:
            raise ValueError("max_shards must be >= 1")
        self.max_shards = int(max_shards)
        self._items: OrderedDict[tuple[object, int], list[dict[str, object]]] = OrderedDict()
        from threading import RLock
        self._lock = RLock()

    def get(
        self,
        key: tuple[object, int],
        loader: Callable[[], list[dict[str, object]]],
    ) -> list[dict[str, object]]:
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
        self._payload = payload
        if payload.get("cache_format") != CACHE_FORMAT:
            raise ValueError("unsupported compiled cache format")
        self._cache_path = Path(cache_path)
        self._shard_cache = shard_cache
        # 清单可在原路径重建。分片按读取实例隔离，避免命中旧清单留下的同名分片。
        self._shard_cache_id = object()
        self._schema = payload["schema"]
        if not isinstance(self._schema, TrainingSchema):
            raise TypeError("compiled cache schema must be a TrainingSchema")
        if (self._schema.sample_schema_version != TRAINING_SAMPLE_SCHEMA_VERSION
                or self._schema.context_schema_version != CANONICAL_CONTEXT_SCHEMA_VERSION):
            raise ValueError("unsupported compiled cache schema version; recompile raw source")
        if "time_seconds" in self._schema.skill_history_fields:
            raise ValueError("compiled cache contains removed skill time_seconds field")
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
        torch = import_torch()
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
                spec.validate_tensor(field, dimensions, torch=torch, stage="cache")
        for spec in STATE_BANK_FIELDS:
            key = spec.name
            value = history_bank[key]
            dtype = spec.torch_dtype(torch)
            spec.validate_tensor(value, dimensions, torch=torch, stage="cache")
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
        self._history_markers = _read_history_marker_bank(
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
        torch = import_torch()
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

    def _get_shard(self, shard_index: int) -> list[dict[str, object]]:
        return self._shard_cache.get(
            (self._shard_cache_id, shard_index),
            lambda shard_index=shard_index: self._load_shard(shard_index),
        )

    def _load_shard(self, shard_index: int) -> list[dict[str, object]]:
        shard_path = self._shard_paths[shard_index]
        payload = safe_torch_load(
            shard_path,
            mmap=True,
            safe_globals=(SceneWindowSchema, StateFeatureGroup, TrainingSchema),
        )
        return self.decode_shard(payload, shard_index)

    def decode_shard(self, payload, shard_index: int) -> list[dict[str, object]]:
        """在读取边界校验两种分片布局，向调用方保持相同的逐样本接口。"""
        if not isinstance(payload, dict) or payload.get("cache_format") != CACHE_FORMAT:
            raise ValueError("invalid compiled cache shard")
        count = min(self._shard_size, self._num_samples - shard_index * self._shard_size)
        if shard_index < 0 or count <= 0:
            raise ValueError("compiled cache shard index out of range")
        if "shard_layout" in payload:
            if payload["shard_layout"] != COLUMN_SHARD_LAYOUT or payload.get("shard_index") != shard_index:
                raise ValueError("invalid compiled cache shard layout or index")
            samples = self._decode_columns(payload, count)
        else:
            samples = self._decode_rows(payload, count)
        for sample in samples:
            end, length = sample.get("history_end"), sample.get("history_length")
            if type(end) is not int or type(length) is not int or not 1 <= end <= len(self._history_bank["action_keys"]) or not 0 <= length <= end - 1:
                raise ValueError("compiled sample must reference the complete history bank")
            index = sample.get("label_index")
            if type(index) is not int or not 0 <= index < self.num_actions or sample.get("label_action_key") != self.action_keys[index]:
                raise ValueError("compiled sample label must match its fixed output action index")
        return samples

    def _validate_scene(self, scene, types, torch):
        if not isinstance(scene, torch.Tensor) or scene.ndim != 2 or scene.shape[-1] != self._data_spec.scene_dim or scene.dtype != torch.float32 or not bool(torch.isfinite(scene).all()):
            raise ValueError("compiled sample scene_vectors must be raw finite FP32 values")
        if not isinstance(types, torch.Tensor) or types.shape != (scene.shape[0],) or types.dtype not in (torch.int32, torch.int64):
            raise ValueError("compiled sample scene_types shape or dtype mismatch")

    def _validate_tensors(self, columns, torch, *, count=None):
        dimensions = tensor_dimensions(self._data_spec, batch=count)
        for spec in CURRENT_STATE_RAW_FIELDS:
            value = columns.get(spec.name)
            spec.validate_tensor(value, dimensions, torch=torch, stage="cache" if count is None else "raw")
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
        torch = import_torch()
        for sample in samples:
            if not isinstance(sample, dict) or tuple(sample.get("action_keys", ())) != self.action_keys:
                raise ValueError("compiled sample output action order mismatch")
            self._validate_tensors(sample, torch)
            self._validate_scene(sample.get("scene_vectors"), sample.get("scene_types"), torch)
        return samples

    def _decode_columns(self, payload, count):
        torch = import_torch()
        if tuple(payload.get("action_keys", ())) != self.action_keys:
            raise ValueError("compiled sample output action order mismatch")
        columns = payload.get("columns")
        if not isinstance(columns, dict) or columns.keys() != set(_TENSOR_COLUMNS):
            raise ValueError("invalid compiled shard tensor columns")
        self._validate_tensors(columns, torch, count=count)
        fields = _scalar_columns(payload.get("fields"), count, torch)
        if fields.keys() != set(_SCALAR_COLUMNS):
            raise ValueError("invalid compiled shard sample fields")
        metadata = _scalar_columns(payload.get("metadata"), count, torch)
        variable = "scene_rows" in payload
        if variable != ("scene_offsets" in payload) or (variable and "scene_vectors" in payload):
            raise ValueError("invalid compiled shard scene layout")
        scene = payload.get("scene_rows" if variable else "scene_vectors")
        types = payload.get("scene_types")
        self._validate_scene(scene, types, torch)
        if variable:
            lengths = _column_lengths(payload["scene_offsets"], count, len(scene))
            fields["scene_vectors"] = scene.split(lengths)
            fields["scene_types"] = types.split(lengths)
        else:
            # 还原后各行场景必须互不影响，不能向调用方返回共享存储的 expand 视图。
            fields["scene_vectors"] = scene.repeat(count, 1, 1).unbind()
            fields["scene_types"] = types.repeat(count, 1).unbind()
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
        fields.update({key: value.unbind() for key, value in columns.items()})
        return [dict(zip(fields, row, strict=True), action_keys=list(self.action_keys))
                for row in zip(*fields.values(), strict=True)]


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
    cache_dir: Path,
    source_path: Path,
    *,
    signature: dict[str, object],
    expected_action_space: ActionSpace,
    shard_cache: CompiledShardCache,
    expected_skill_vocab: SkillVocab | None = None,
    expected_config: dict[str, object] | None = None,
) -> CompiledCacheReader | None:
    """只读取当前目录布局和格式；旧产物进入正常重编译路径。"""
    return load_compiled_cache(
        cache_path_for_source(cache_dir, source_path), source_path, signature=signature,
        expected_action_space=expected_action_space, shard_cache=shard_cache,
        expected_skill_vocab=expected_skill_vocab, expected_config=expected_config,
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
    conversion_version: str = DEFAULT_CONVERSION_VERSION,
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
        "conversion_version": str(conversion_version),
    }


def load_compiled_cache(
    cache_path: Path,
    source_path: Path,
    *,
    signature: dict[str, object],
    expected_action_space: ActionSpace,
    shard_cache: CompiledShardCache,
    expected_skill_vocab: SkillVocab | None = None,
    expected_config: dict[str, object] | None = None,
) -> CompiledCacheReader | None:
    """按 raw 签名及调用方的动作、完整技能词表校验 manifest，不读取 YAML。"""
    del source_path
    cache_path = Path(cache_path)
    if not cache_path.is_file():
        return None

    try:
        payload = safe_torch_load(
            cache_path,
            mmap=True,
            safe_globals=(SceneWindowSchema, StateFeatureGroup, TrainingSchema),
        )
    except MemoryError:
        # 内存不足不能触发缓存重建，必须交由调用方处理。
        raise
    except Exception:
        # 第三方反序列化的异常类型不固定；读取失败仍按缓存未命中处理。
        logger.debug("缓存读取失败，视为未命中：%s", cache_path, exc_info=True)
        return None
    if not isinstance(payload, dict) or payload.get("cache_format") != CACHE_FORMAT:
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
