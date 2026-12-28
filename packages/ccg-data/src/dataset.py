"""从最终 compiled cache 读取训练样本的数据集。"""

from __future__ import annotations

from bisect import bisect_right
from functools import cached_property
from itertools import pairwise
from pathlib import Path

from ccg_config.versions import TRAINING_SAMPLE_SCHEMA_VERSION
from ccg_contracts.action_space import ActionSpace
from ccg_contracts.context_fields import (
    HISTORY_BANK_FIELDS,
    HISTORY_BANK_METADATA_NAMES,
    RAW_SCENE_FIELDS,
    STATE_BANK_FIELDS,
)
from ccg_contracts.skill_vocab import SkillVocab
from ccg_kernels.pytorch.backend import Dataset
from ccg_runtime.data.file_inventory import FileInventory
from ccg_runtime.data.layout import is_validation_path

from .cache.compiled_cache import (
    DEFAULT_CACHE_MAX_SHARDS,
    DEFAULT_CACHE_SHARD_SIZE,
    CompiledCacheReader,
    CompiledShardCache,
    cache_path_for_source,
    load_compiled_cache_for_source,
)
from .cache.source_selection import select_training_raw_path_groups
from .encoding.history_window import (
    history_window_length,
    scene_window_end_times,
    visible_scene_count,
)
from .encoding.normalizer import Normalizer
from .sampler import TrainingWindow


class TrainingDataset(Dataset):
    """按 raw source 对应的最终 compiled cache 读取训练样本。"""

    def __init__(
        self,
        source_paths: Path | list[Path],
        *,
        max_files: int | None = None,
        expected_action_space: ActionSpace,
        normalizer: Normalizer,
        job_tag: str | None = None,
        skill_vocab: SkillVocab | None = None,
        max_history: int | None = None,
        context_capacity: int,
        history_reset_keep: int = 8,
        int_dtype,
        float_dtype,
        cache_dir: Path,
        compiled_cache_shard_size: int = DEFAULT_CACHE_SHARD_SIZE,
        compiled_cache_max_shards: int = DEFAULT_CACHE_MAX_SHARDS,
        mtp_depth: int = 0,
    ):
        if not source_paths:
            raise ValueError("TrainingDataset requires at least one raw source path")
        if cache_dir is None:
            raise ValueError("TrainingDataset requires a compiled cache directory")

        self._int_dtype = int_dtype
        self._float_dtype = float_dtype
        self._normalizer = normalizer
        self._expected_action_space = expected_action_space
        if job_tag is not None:
            normalizer.ensure_job_resources(job_tag)
        self._max_history = max_history
        self._context_capacity = context_capacity
        self._history_reset_keep = history_reset_keep
        self._context_request_times: dict[object, tuple[float, ...]] = {}
        if type(context_capacity) is not int or context_capacity < 1:
            raise ValueError("context_capacity must be a positive integer")
        if compiled_cache_shard_size < 1:
            raise ValueError("compiled_cache_shard_size must be >= 1")
        if compiled_cache_max_shards < 1:
            raise ValueError("compiled_cache_max_shards must be >= 1")
        if type(mtp_depth) is not int or mtp_depth < 0:
            raise ValueError("mtp_depth must be a nonnegative integer")
        self._mtp_depth = mtp_depth
        self._compiled_cache_shard_size = int(compiled_cache_shard_size)
        self._compiled_cache_max_shards = int(compiled_cache_max_shards)
        self._cache_dir = Path(cache_dir).resolve()
        self._shard_cache = CompiledShardCache(self._compiled_cache_max_shards)
        self._skill_vocab = skill_vocab
        self._manifest_stamps = {}

        if isinstance(source_paths, Path):
            if job_tag is None:
                raise ValueError("training job_tag is required for compiled cache loading")
            selected = self._select_readers(source_paths, max_files, job_tag)
            self._source_paths = tuple(selected)
            readers = selected.values()
        else:
            paths = []
            for source in map(Path, source_paths):
                path = source.resolve()
                if is_validation_path(source.absolute()) or is_validation_path(path):
                    raise ValueError(f"训练不能使用 VAL 对照数据：{source}")
                paths.append(path)
            self._source_paths = tuple(paths)
            readers = map(self._load_required_reader, self._source_paths)

        self._readers: list[CompiledCacheReader] = []
        reference_reader = None
        for source_path, reader in zip(self._source_paths, readers, strict=True):
            if reference_reader is None:
                reference_reader = reader
                self._schema = reader.schema
                self._job_tag = reader.job_tag
                self._num_actions = reader.num_actions
                self._skill_feature_names = reader.skill_feature_names
                self._action_keys = reader.action_keys
                self._action_to_vocab_id = reader.action_to_vocab_id
                self._action_is_gcd = reader.action_is_gcd
                self._skill_vocab = skill_vocab or SkillVocab.build_from_job_tag(self._job_tag)

            self._assert_reader_compatible(reader)
            self._skill_vocab.assert_matches(reader.vocab_signature, context=f"compiled cache {source_path}")
            self._readers.append(reader)

        self._sample_offsets = [0]
        for reader in self._readers:
            self._sample_offsets.append(self._sample_offsets[-1] + reader.num_samples)

    @property
    def schema(self):
        return self._schema

    @property
    def skill_vocab(self) -> SkillVocab:
        return self._skill_vocab

    @property
    def skill_feature_names(self) -> tuple[str, ...]:
        return self._skill_feature_names

    @property
    def job_tag(self) -> str:
        """训练数据中的职业标识。"""
        return self._job_tag

    @property
    def normalizer(self) -> Normalizer:
        """返回构建当前数据集时使用的归一化器。"""
        return self._normalizer

    @property
    def num_actions(self) -> int:
        """固定动作输出词表的宽度。"""
        return self._num_actions

    @property
    def state_dim(self) -> int:
        """训练数据定义的状态向量维度。"""
        return self.state_layout.state_dim

    @cached_property
    def state_layout(self):
        return self._schema.state_layout(self.action_keys)

    @property
    def base_state_dim(self) -> int:
        return self.state_layout.base_state_dim

    @property
    def scene_dim(self) -> int:
        """训练数据定义的 scene 向量维度。"""
        return self._schema.scene_feature_dim()

    @property
    def num_scene_types(self) -> int:
        """训练数据定义的 scene 类型数量。"""
        if not self._schema.scene_windows:
            return 0
        return max(window.scene_type_id for window in self._schema.scene_windows) + 1

    @property
    def action_keys(self) -> tuple[str, ...]:
        """固定动作输出词表的索引顺序。"""
        return self._action_keys

    @property
    def action_to_vocab_id(self) -> tuple[int, ...]:
        return self._action_to_vocab_id

    @property
    def action_is_gcd(self) -> tuple[bool, ...]:
        return self._action_is_gcd

    def __len__(self) -> int:
        return self._sample_offsets[-1]

    def supervision_windows(self) -> tuple[tuple[range, ...], ...]:
        """每场独立规划监督窗口，存储分片不改变历史前缀和窗口边界。"""
        inventory = FileInventory(self._cache_dir / ".training-windows.json", context={
            "window_plan": 1,
            "sample_schema": TRAINING_SAMPLE_SCHEMA_VERSION,
            "context_capacity": self._context_capacity,
            "history_reset_keep": self._history_reset_keep,
            "max_history": self._max_history,
        })
        groups = []
        for source, reader, offset in zip(self._source_paths, self._readers, self._sample_offsets[:-1], strict=True):
            if not reader.num_samples:
                continue
            manifest = cache_path_for_source(self._cache_dir, source)
            ends = inventory.check(
                manifest, paths=(source, manifest, *reader.shard_paths),
                validate=lambda reader=reader: (self._supervision_window_ends(reader), ()),
                validate_cached=lambda value, count=reader.num_samples: _valid_window_ends(value, count),
            )
            if ends is None or FileInventory.snapshot((source, manifest)) != self._manifest_stamps[source]:
                raise ValueError(f"规划训练窗口期间训练缓存发生变化：{source}")
            groups.append(tuple(range(offset + a, offset + b) for a, b in pairwise((0, *ends))))
        inventory.save()
        return tuple(groups)

    def _supervision_window_ends(self, reader: CompiledCacheReader) -> list[int]:
        ends = []
        for first in range(0, reader.num_samples, reader.shard_size):
            stop = min(first + reader.shard_size, reader.num_samples)
            if first:
                previous = self._prepare_sample(reader.sample(first - 1), reader, first - 1, targets=False)
                current = self._prepare_sample(reader.sample(first), reader, first, previous, targets=False)
                if _shares_prefix(previous, current):
                    ends.pop()

            if self._max_history is None and reader.has_aligned_history(first // reader.shard_size):
                index = first
                while index < stop:
                    sample = self._prepare_sample(reader.sample(index), reader, index, targets=False)
                    length = sample["history_length"]
                    visible = visible_scene_count(sample["_history_budget"], length)
                    capacity = (self._context_capacity - visible - 1) // 2
                    # 到下一次重置前，新增决策只占用一对状态和动作。
                    index = min(stop, index + capacity - length + 1)
                    ends.append(index)
                continue

            previous = None
            for index, raw in enumerate(reader.samples(range(first, stop)), first):
                sample = self._prepare_sample(raw, reader, index, previous, targets=False)
                if previous is not None and not _shares_prefix(previous, sample):
                    ends.append(index)
                previous = sample
            ends.append(stop)
        return ends

    def __getstate__(self):
        """Windows worker 只传递 raw source 路径，避免 pickle 整份 cache payload。"""
        state = self.__dict__.copy()
        state["_readers"] = None
        state["_shard_cache"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._shard_cache = CompiledShardCache(self._compiled_cache_max_shards)
        self._readers = [self._load_required_reader(source_path) for source_path in self._source_paths]

    def _select_readers(self, data_dir: Path, max_files: int | None, job_tag: str) -> dict[Path, CompiledCacheReader]:
        groups = select_training_raw_path_groups(data_dir, max_files)
        if not groups:
            raise FileNotFoundError(f"没有训练 JSON：{data_dir}")

        readers: dict[Path, CompiledCacheReader] = {}

        def valid(source: Path) -> bool:
            reader = self._load_reader(source)
            if reader is None or reader.num_samples <= 0 or reader.job_tag != job_tag:
                return False
            readers[source] = reader
            return True

        missing = []
        for group in groups:
            available = len(group.select(valid))
            if available < group.target_count:
                missing.append(f"{group.directory_name}: {available}/{group.target_count}")
        if missing:
            raise FileNotFoundError(
                "训练缓存缺失或已过期（" + ", ".join(missing) + "）；请先运行训练文件转换：./ffxiv_ccg.sh --action convert"
            )
        return readers

    def _load_reader(self, source_path: Path) -> CompiledCacheReader | None:
        manifest = cache_path_for_source(self._cache_dir, source_path)
        stamp = FileInventory.snapshot((source_path, manifest))
        reader = load_compiled_cache_for_source(
            source_path,
            cache_dir=self._cache_dir,
            int_dtype=self._int_dtype,
            float_dtype=self._float_dtype,
            normalizer=self._normalizer,
            shard_size=self._compiled_cache_shard_size,
            expected_action_space=self._expected_action_space,
            expected_skill_vocab=self._skill_vocab,
            shard_cache=self._shard_cache,
        )
        if reader is not None:
            self._manifest_stamps[source_path] = stamp
        return reader

    def _load_required_reader(self, source_path: Path) -> CompiledCacheReader:
        reader = self._load_reader(source_path)
        if reader is None:
            raise FileNotFoundError(
                f"compiled cache not found or stale for raw source: {source_path}"
            )
        return reader

    def _assert_reader_compatible(self, reader) -> None:
        self._schema.assert_compatible_with(reader.schema)
        if reader.job_tag != self._job_tag:
            raise ValueError(f"compiled cache job_tag mismatch: {reader.job_tag!r} != {self._job_tag!r}")
        if reader.num_actions != self._num_actions:
            raise ValueError(
                f"compiled cache action count mismatch: {reader.num_actions} != {self._num_actions}"
            )
        if reader.skill_feature_names != self._skill_feature_names:
            raise ValueError("compiled cache skill numeric feature layout mismatch")
        if reader.action_keys != self._action_keys or reader.action_to_vocab_id != self._action_to_vocab_id or reader.action_is_gcd != self._action_is_gcd:
            raise ValueError("compiled cache action output mapping mismatch")

    def __getitem__(self, index: int | range | TrainingWindow) -> dict[str, object]:
        crop_seed = None
        if isinstance(index, TrainingWindow):
            index, crop_seed = index
        if isinstance(index, range):
            reader_index, last = self._resolve_sample_ref(index.stop - 1)
            reader = self._readers[reader_index]
            window = self._prepare_sample(reader.sample(last), reader, last)
            window["_decisions"] = reader.decision_rows(last + 1 - len(index), last + 1)
            if crop_seed is not None:
                window["_crop_seed"] = crop_seed
            return window
        reader_index, sample_idx = self._resolve_sample_ref(index)
        reader = self._readers[reader_index]
        return self._prepare_sample(reader.sample(sample_idx), reader, sample_idx)

    def __getitems__(self, indices: list[int] | list[range] | list[TrainingWindow]) -> list[dict[str, object]]:
        """批量读取 DataLoader 请求，避免同一 shard 重复执行单样本查找。"""
        if not indices:
            return []
        if isinstance(indices[0], (range, TrainingWindow)):
            return [self[index] for index in indices]
        references = [self._resolve_sample_ref(index) for index in indices]
        grouped: dict[int, list[tuple[int, int]]] = {}
        for output_index, (reader_index, sample_idx) in enumerate(references):
            grouped.setdefault(reader_index, []).append((output_index, sample_idx))

        results: list[dict[str, object] | None] = [None] * len(indices)
        for reader_index, grouped_indices in grouped.items():
            reader = self._readers[reader_index]
            samples = reader.samples([sample_idx for _, sample_idx in grouped_indices])
            previous = None
            for (output_index, sample_idx), sample in zip(grouped_indices, samples, strict=True):
                previous = self._prepare_sample(sample, reader, sample_idx, previous)
                results[output_index] = previous
        if any(sample is None for sample in results):
            raise RuntimeError("compiled batch fetch returned an incomplete sample batch")
        return [sample for sample in results if sample is not None]

    def _prepare_sample(
        self,
        sample: dict[str, object],
        reader: CompiledCacheReader,
        sample_idx: int,
        previous: dict[str, object] | None = None,
        *,
        targets: bool = True,
    ) -> dict[str, object]:
        sample = self._attach_history_bank(sample, reader)
        sample["_history_markers"] = reader.history_markers(sample_idx, sample=sample)
        if targets and self._mtp_depth:
            sample["mtp_targets"] = reader.future_labels(sample_idx, self._mtp_depth)
        if tuple(sample["action_keys"]) != self._action_keys:
            raise ValueError("compiled sample action output order mismatch")

        history_length = int(sample["history_length"])
        bank_id = sample["history_bank_id"]
        time_index = self.state_layout.request_time_index
        # 同批相邻样本通常共享整场窗口；逐行场景确实相同时才复用终点。
        if (previous is not None and sample["scene_abs_values"].equal(previous["scene_abs_values"])
                and sample["scene_types"].equal(previous["scene_types"])):
            ends = previous["_history_budget"]["scene_end_times"]
        else:
            ends = scene_window_end_times(sample["scene_abs_values"], sample["scene_types"], self.schema)
        request_times = self._context_request_times.get(bank_id)
        if request_times is None:
            # 分片顺序读取只需缓存当前源，已发出的样本仍持有各自的时间序列。
            request_times = tuple(sample["history_bank_state_abs_values"][1:, time_index].tolist())
            self._context_request_times = {bank_id: request_times}
        # 正式窗口只在这里规划；随机裁短只需具名预算与缓存时间，不接触 bank 布局。
        budget = {
            "context_capacity": self._context_capacity,
            "total_history": int(sample["history_end"]) - 1,
            "request_times": request_times,
            "scene_end_times": ends,
            "current_request_time": float(sample["current_state_abs_values"][time_index]),
            "history_markers": sample["_history_markers"],
        }
        # _attach_history_bank 已复制样本字典，裁剪只更新本次读取的窗口。
        sample["_history_budget"] = budget
        sample["history_length"] = min(history_length, history_window_length(
            reset_keep=self._history_reset_keep, max_history=self._max_history, **budget,
        ))
        return sample

    def _attach_history_bank(
        self,
        sample: dict[str, object],
        reader: CompiledCacheReader,
    ) -> dict[str, object]:
        """把 source 级 bank 以只读引用挂到样本，避免复制每个历史窗口。"""
        if "history_end" not in sample:
            raise ValueError("compiled sample is missing compact history_end")
        attached = dict(sample)
        # cache 磁盘字段与 raw batch 的阶段命名在读取入口明确映射。
        for field in RAW_SCENE_FIELDS:
            if field.cache_name is not None:
                attached[field.name] = attached.pop(field.cache_name)
        bank = reader.history_bank
        for field in HISTORY_BANK_FIELDS:
            key = field.name
            attached[f"history_bank_{key}"] = bank[key]
        for key in HISTORY_BANK_METADATA_NAMES:
            attached[f"history_bank_{key}"] = bank[key]
        attached["history_bank_id"] = reader.history_bank_id
        return attached

    def _resolve_sample_ref(self, index: int) -> tuple[int, int]:
        if not 0 <= index < len(self):
            raise IndexError(f"training sample index out of range: {index}")
        reader_index = bisect_right(self._sample_offsets, index) - 1
        return reader_index, index - self._sample_offsets[reader_index]


def _shares_prefix(previous, current):
    # 排队可能使实际历史停滞或跳行，只有完整的上一决策进入历史后才能共用前缀。
    end = previous["history_end"]
    return (
        current["metadata"]["step"] == previous["metadata"]["step"] + 1
        and current["history_end"] == end + 1
        and current["history_length"] == previous["history_length"] + 1
        and current["_history_markers"] == previous["_history_markers"]
        and current["history_bank_action_keys"][end] == previous["label_action_key"]
        and all(current[f.name].equal(previous[f.name]) for f in RAW_SCENE_FIELDS)
        and all(current[f"history_bank_{f.name}"][end].equal(previous[f"current_{f.name}"]) for f in STATE_BANK_FIELDS)
    )


def _valid_window_ends(value: object, count: int) -> bool:
    return (
        isinstance(value, list) and bool(value) and value[-1] == count
        and all(type(end) is int and end > start for start, end in pairwise((0, *value)))
    )
