"""通过进程内 Rust 状态机后端执行模型自回归回放。"""

from __future__ import annotations

import logging
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from threading import RLock
from typing import Self

import torch
from ccg_fflogs_convert.cache import (
    load_raw_compiled_cache,
    precompile_raw_training_caches,
)
from ccg_runtime.inprocess_backend import InProcessEngine
from ccg_runtime.json_io import read_json
from ccg_runtime.state_machine_types import ObservationResult

from common.game.config import load_project_config
from common.game.skills import SkillBook
from common.policy.data import ActionSpace, Normalizer, SkillVocab
from common.policy.data.cache.compiled_cache import (
    CompiledCacheReader,
    CompiledShardCache,
    cache_path_for_source,
)
from common.policy.model.repetition import apply_repetition_penalty
from common.pytorch.precision import load_precision_config

from .backends import (
    OrtPolicyBackend,
    PolicyBackend,
    PyTorchPolicyBackend,
    validate_backend_vocab,
)
from .config import AutoregressiveReplayConfig
from .context import LiveBatchBuilder, SceneTemplateProvider, observe_live_context
from .scheduler import (
    DecisionScheduler,
    decision_timing,
    gcd_request_delay,
    is_gcd_decision,
)

GCD_ACTION_KIND = "gcd"
OGCD_WAIT_ACTION_KEY = "ogcd_wait"
EVENT_TIME_EPSILON = 1e-6
EVENT_SAFETY_MULTIPLIER = 32
EVENT_SAFETY_LIMIT_WITHOUT_ACTION_CAP = 1_000_000
logger = logging.getLogger(__name__)


def _trajectory_end_time(config: AutoregressiveReplayConfig, initial_timestamp: float) -> float | None:
    end = config.scene_duration_seconds
    if config.max_duration_seconds is None:
        return end
    limit = initial_timestamp + config.max_duration_seconds
    return limit if end is None else min(end, limit)


def _load_scene_duration_seconds(scene_json_path: Path) -> float | None:
    """从 raw scene 的 fights 元数据读取以 0 为起点的战斗时长。"""
    try:
        payload = read_json(scene_json_path)
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    fights = payload.get("fights")
    if not isinstance(fights, list):
        return None
    requested_fight_id = payload.get("fight_id")
    candidates = [
        fight
        for fight in fights
        if isinstance(fight, dict)
        and (
            requested_fight_id is None
            or fight.get("id") == requested_fight_id
        )
    ]
    if not candidates:
        candidates = [fight for fight in fights if isinstance(fight, dict)]
    durations = []
    for fight in candidates:
        try:
            duration = (float(fight["end_time"]) - float(fight["start_time"])) / 1000.0
        except (KeyError, TypeError, ValueError):
            continue
        if duration > 0.0:
            durations.append(duration)
    return max(durations) if durations else None


def read_replay_cumulative_potency(state: ObservationResult) -> tuple[float, float]:
    """从最终秒制观测读取真实执行威力，不依赖模型输入或历史长度。"""
    metrics = state.context.get("execution_metrics", {})
    try:
        return float(metrics["cumulative_potency"]), float(metrics["cumulative_dot_potency"])
    except (KeyError, ValueError, TypeError):
        raise RuntimeError("Rust seconds observation lacks cumulative potency execution metrics") from None


class NoLegalActionError(RuntimeError):
    """当前时刻没有合法动作，但时间推进后可能恢复。"""


@dataclass(frozen=True)
class ReplayRow:
    """一次 live 决策的可读记录。"""

    gcd_step: int
    action_key: str
    probability: float
    top_actions: tuple[tuple[str, float, float, bool], ...]
    forced: bool = False
    reference_action_key: str | None = None


@dataclass(frozen=True)
class ReplaySnapshot:
    """完整自回归轨迹中的一个固定决策状态（决策时刻的上下文原料）。

    历史消融直接复用缓存的 canonical 上下文做截断重算，不需要恢复
    后端状态；scene 向量来自 scene provider（模板固定整场）。
    """

    canonical: dict[str, object]
    reference_row: ReplayRow
    # 调度阶段只用于调用方动作过滤，不作为模型数值输入。
    gcd_phase: bool
    history_markers: tuple[dict[str, object], ...] = ()


@dataclass(frozen=True)
class ReplayResult:
    """回放结果和运行元数据。"""

    rows: tuple[ReplayRow, ...]
    checkpoint_path: Path | None
    scene_json_path: Path
    device: str
    history_limit: int | None = None
    is_history_ablation: bool = False
    backend_name: str = "pytorch"
    execution_provider: str | None = None
    model_source_path: Path | None = None
    backend_metrics: dict[str, object] | None = None
    output_gcds: int | None = None
    cumulative_potency: float | None = None
    cumulative_dot_potency: float | None = None
    ppg: float | None = None


def _load_replay_cache(
    config: AutoregressiveReplayConfig,
    job_tag: str,
    normalizer: Normalizer,
    *,
    expected_action_space: ActionSpace,
    expected_skill_vocab: SkillVocab,
    shard_cache: CompiledShardCache | None = None,
    engine: InProcessEngine,
) -> CompiledCacheReader:
    """按模型保存的契约读取 cache；兼容当前转换配置时才允许补编译。"""
    if engine is None:
        raise ValueError("replay cache loading requires a shared engine")
    normalizer.ensure_job_resources(job_tag)
    precision = load_precision_config()
    load_kwargs = {
        "cache_dir": config.cache_dir,
        "normalizer": normalizer,
        "expected_action_space": expected_action_space,
        "expected_skill_vocab": expected_skill_vocab,
        "int_dtype": precision.resolve_int_dtype(),
        "float_dtype": precision.resolve_float_dtype(),
        "shard_size": config.cache_shard_size,
        "max_shards": config.cache_max_shards,
    }
    if shard_cache is not None:
        load_kwargs["shard_cache"] = shard_cache
    reader = load_raw_compiled_cache(config.scene_json_path, **load_kwargs)
    if reader is not None:
        return reader

    logger.info("回放缓存缺失或过期，补编译 %s", config.scene_json_path)
    precompile_raw_training_caches(
        [config.scene_json_path],
        job_tag=job_tag,
        normalizer=normalizer,
        expected_action_space=expected_action_space,
        expected_skill_vocab=expected_skill_vocab,
        int_dtype=load_kwargs["int_dtype"],
        float_dtype=load_kwargs["float_dtype"],
        cache_dir=config.cache_dir,
        shard_size=config.cache_shard_size,
        max_workers=1,
        max_shards=config.cache_max_shards,
        engine=engine,
    )
    reader = load_raw_compiled_cache(config.scene_json_path, **load_kwargs)
    if reader is None:
        raise FileNotFoundError(
            "compiled cache not found or stale for replay raw JSON after compilation: "
            f"{config.scene_json_path}"
        )
    return reader


def _cache_file_fingerprint(path: Path) -> tuple[int, int] | None:
    """返回 cache manifest 的大小和修改时间，用于避免复用过期 reader。"""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return int(stat.st_size), int(stat.st_mtime_ns)


class ReplayCacheStore:
    """跨多条 replay 轨迹复用 compiled cache reader 与 shard LRU。"""

    def __init__(self, *, max_shards: int, max_readers: int = 16):
        if max_readers < 1:
            raise ValueError("max_readers must be positive")
        self._lock = RLock()
        self._max_readers = max_readers
        self._shard_cache = CompiledShardCache(max_shards)
        self._readers: OrderedDict[tuple[object, ...], CompiledCacheReader] = OrderedDict()
        self._cache_fingerprints: dict[
            str,
            tuple[tuple[int, int], tuple[int, int] | None],
        ] = {}

    def load(
        self,
        config: AutoregressiveReplayConfig,
        *,
        job_tag: str,
        normalizer: Normalizer,
        expected_action_space: ActionSpace,
        expected_skill_vocab: SkillVocab,
        engine: InProcessEngine,
    ) -> CompiledCacheReader:
        """共享 reader 与 shard；并发首次加载只执行一次，缓存容量有界。"""
        with self._lock:
            return self._load(
                config, job_tag=job_tag, normalizer=normalizer,
                expected_action_space=expected_action_space, engine=engine,
                expected_skill_vocab=expected_skill_vocab,
            )

    def prepare(self, configs, *, job_tag, normalizer, expected_action_space, expected_skill_vocab, engine, workers):
        """按缓存契约集中补编译；使用尚未被回放占用的共享队列容量。"""
        groups = {}
        for config in configs:
            key = (Path(config.cache_dir).resolve(), config.cache_shard_size, config.cache_max_shards)
            groups.setdefault(key, []).append(Path(config.scene_json_path))
        precision = load_precision_config()
        for (cache_dir, shard_size, max_shards), paths in groups.items():
            precompile_raw_training_caches(
                paths, job_tag=job_tag, normalizer=normalizer,
                expected_action_space=expected_action_space,
                expected_skill_vocab=expected_skill_vocab,
                int_dtype=precision.resolve_int_dtype(), float_dtype=precision.resolve_float_dtype(),
                cache_dir=cache_dir, shard_size=shard_size, max_shards=max_shards,
                max_workers=workers, engine=engine,
            )

    def _load(self, config, *, job_tag, normalizer, expected_action_space, expected_skill_vocab, engine):
        source_path = Path(config.scene_json_path).resolve()
        source_stat = source_path.stat()
        cache_path = cache_path_for_source(config.cache_dir, source_path).resolve()
        cache_key = str(cache_path).lower()
        cache_fingerprint = _cache_file_fingerprint(cache_path)
        source_fingerprint = (int(source_stat.st_size), int(source_stat.st_mtime_ns))
        generation = (source_fingerprint, cache_fingerprint)
        previous_fingerprint = self._cache_fingerprints.get(cache_key)
        if (
            cache_key in self._cache_fingerprints
            and previous_fingerprint != generation
        ):
            # shard key 只包含 cache path 和 shard index；manifest 被原子替换
            # 后必须清空旧 shard，避免新旧 cache 同名时读到旧 tensor。
            self._shard_cache.clear()
            self._readers.clear()
        self._cache_fingerprints[cache_key] = generation
        reader_key = (
            cache_key,
            job_tag,
            int(source_stat.st_size),
            int(source_stat.st_mtime_ns),
            config.cache_shard_size,
            config.cache_max_shards,
            repr(normalizer.cache_signature),
            expected_action_space,
            tuple(expected_skill_vocab),
            cache_fingerprint,
        )
        reader = self._readers.get(reader_key)
        if reader is None:
            reader = _load_replay_cache(
                config,
                job_tag,
                normalizer,
                expected_action_space=expected_action_space,
                expected_skill_vocab=expected_skill_vocab,
                shard_cache=self._shard_cache,
                engine=engine,
            )
            # 缺失 cache 时本次调用可能触发编译，重新记录 manifest 指纹。
            cache_fingerprint = _cache_file_fingerprint(cache_path)
            self._cache_fingerprints[cache_key] = (source_fingerprint, cache_fingerprint)
            reader_key = (*reader_key[:-1], cache_fingerprint)
            self._readers[reader_key] = reader
        self._readers.move_to_end(reader_key)
        while len(self._readers) > self._max_readers:
            self._readers.popitem(last=False)
        live_paths = {key[0] for key in self._readers}
        self._cache_fingerprints = {
            key: value for key, value in self._cache_fingerprints.items() if key in live_paths
        }
        return reader


class AutoregressiveReplaySession:
    """可复用的 replay 运行时资源。

    session 顺序服务多条轨迹，共享引擎、compiled cache reader/shard LRU
    和静态职业资源；缓存补编译复用同一引擎，完成后再创建回放队列。
    每条轨迹由 :meth:`reset` 恢复到空战斗状态。
    session 不是线程安全对象，调用方必须串行运行轨迹。
    """

    def __init__(
        self,
        config: AutoregressiveReplayConfig,
        *,
        backend,
        cache_store: ReplayCacheStore | None = None,
        engine: InProcessEngine,
    ):
        if engine is None:
            raise ValueError("replay session requires a shared engine")
        self.backend = backend
        self.device = self.backend.input_device
        self.data_spec = self.backend.data_spec
        self.input_contract = self.backend.input_contract
        if engine.job_tag != self.data_spec.job_tag:
            raise ValueError("replay session job must match the shared engine")
        if config.job_tag and self.data_spec.job_tag != config.job_tag:
            raise ValueError(
                f"replay job_tag mismatch: checkpoint={self.data_spec.job_tag!r} "
                f"configured={config.job_tag!r}"
            )
        self.vocab = self.input_contract.create_skill_vocab()
        validate_backend_vocab(self.backend, self.vocab)
        self.normalizer = self.input_contract.create_normalizer()
        self.cache_store = (
            ReplayCacheStore(max_shards=config.cache_max_shards)
            if cache_store is None
            else cache_store
        )
        project_config = load_project_config(job_tag=self.data_spec.job_tag)
        self.skill_book = SkillBook.from_project_config(project_config)
        self._initial_config = config
        self._engine = engine
        self._state_machine = None
        self._closed = False

    @property
    def state_machine(self):
        """缓存准备结束后才占用回放队列，单会话补编译也复用同一引擎。"""
        if self._closed:
            raise RuntimeError("replay session is already closed")
        if self._state_machine is None:
            self._state_machine = self._engine.create_backend(
                actual_base_gcd=self._initial_config.base_gcd,
                max_history=None,
            )
        return self._state_machine

    def load_reader(self, config: AutoregressiveReplayConfig):
        """读取指定场景的 reader，场景之间共享 shard LRU。"""
        if self._closed:
            raise RuntimeError("replay session is already closed")
        # load_reader 开始下一条轨迹；释放旧队列，为可能的补编译留出容量。
        if self._state_machine is not None:
            self._state_machine.close()
            self._state_machine = None
        return self.cache_store.load(
            config,
            job_tag=self.data_spec.job_tag,
            normalizer=self.normalizer,
            expected_action_space=ActionSpace.from_data_spec(self.data_spec),
            expected_skill_vocab=self.vocab,
            engine=self._engine,
        )

    def reset(
        self,
        config: AutoregressiveReplayConfig,
        *,
        initial_timestamp: float = 0.0,
    ) -> float:
        """重置状态机与模型运行时缓存，开始一条独立轨迹。"""
        if self._closed:
            raise RuntimeError("replay session is already closed")
        if config.job_tag and config.job_tag != self.data_spec.job_tag:
            raise ValueError(
                f"replay session job_tag mismatch: {self.data_spec.job_tag!r} "
                f"configured={config.job_tag!r}"
            )
        self.backend.configure_cache(config.use_kv_cache)
        init_kwargs = {
            "actual_base_gcd": config.base_gcd,
            "max_history": None,
            "initial_timestamp": initial_timestamp,
        }
        if config.scene_duration_seconds is not None:
            fight_end = _trajectory_end_time(config, initial_timestamp)
            init_kwargs["fight_remaining"] = max(0.0, fight_end - initial_timestamp)
        self.state_machine.init(**init_kwargs)
        return float(initial_timestamp)

    def close(self) -> None:
        """释放状态机后端会话；重复调用安全。"""
        if self._closed:
            return
        self._closed = True
        if self._state_machine is not None:
            self._state_machine.close()
            self._state_machine = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class AutoregressiveReplay:
    """借用已有会话，在 Rust 队列上逐步执行模型 Top-1 合法动作。"""

    def __init__(
        self,
        config: AutoregressiveReplayConfig,
        *,
        session: AutoregressiveReplaySession,
        sampling_seed: int | None = None,
        record_decision: Callable[[dict, dict[str, int], list[str], int, torch.Tensor], None] | None = None,
    ):
        if session is None:
            raise ValueError("replay requires a shared session")
        scene_duration = config.scene_duration_seconds
        if scene_duration is None:
            scene_duration = _load_scene_duration_seconds(config.scene_json_path)
        self.config = replace(config, scene_duration_seconds=scene_duration)
        self._session = session
        self.backend = self._session.backend
        self.device = self._session.device
        self._record_decision = record_decision
        self._sampling_generator = (
            None if sampling_seed is None else torch.Generator(device=self.device).manual_seed(sampling_seed)
        )
        self.data_spec = self._session.data_spec
        self.input_contract = self._session.input_contract
        self.vocab = self._session.vocab
        self.backend.configure_cache(config.use_kv_cache)

        reader = self._session.load_reader(config)
        if reader.job_tag != self.data_spec.job_tag:
            raise ValueError(
                f"scene compiled cache job_tag mismatch: {reader.job_tag!r} != {self.data_spec.job_tag!r}"
            )
        self.input_contract.schema.assert_compatible_with(reader.schema)
        if tuple(reader.skill_feature_names) != tuple(self.data_spec.skill_feature_names):
            raise ValueError("scene compiled cache skill feature layout mismatch")
        self.skill_book = self._session.skill_book
        self._state_machine = self._session.state_machine
        scene_provider = SceneTemplateProvider(
            reader,
            initial_sample_index=config.scene_sample_index,
            enabled=config.scene_mode == "cache",
            backend=self._state_machine,
        )
        self.scene_provider = scene_provider
        self.batcher = LiveBatchBuilder(
            backend=self._state_machine,
            vocab=self.vocab,
            normalizer=self._session.normalizer,
            schema=reader.schema,
            skill_feature_names=reader.skill_feature_names,
            scene_provider=scene_provider,
            device=self.device,
            max_history=config.max_history,
            model_config=self._session.backend.model_config,
            action_keys=self.data_spec.action_keys,
            action_is_gcd=self.data_spec.action_is_gcd,
        )

    def _reset_for_trajectory(self, *, initial_timestamp: float = 0.0):
        """恢复独立轨迹的状态机与模型运行时缓存。"""
        self.scene_provider.reset()
        self._session.reset(self.config, initial_timestamp=initial_timestamp)
        return self._state_machine.observe_at(initial_timestamp)

    def run(self) -> ReplayResult:
        rows, _snapshots, final_state = self._generate_full_trajectory(capture_snapshots=False)
        return self._build_result(
            rows,
            history_limit=self.config.max_history,
            final_state=final_state,
        )

    def run_history_ablation(self, history_limits: tuple[int, ...]) -> tuple[ReplayResult, ...]:
        """先生成一条完整轨迹，再在相同决策状态上消融早期历史。"""
        if not history_limits:
            raise ValueError("history ablation requires at least one history limit")
        if any(limit < 0 for limit in history_limits):
            raise ValueError(f"history limits must be >= 0, got {history_limits}")
        if len(set(history_limits)) != len(history_limits):
            raise ValueError(f"history limits must be unique, got {history_limits}")

        full_rows, snapshots, final_state = self._generate_full_trajectory()
        results = [
            self._build_result(
                full_rows,
                history_limit=self.config.max_history,
                final_state=final_state,
            )
        ]
        self.backend.configure_cache(False)
        try:
            for history_limit in history_limits:
                rows = [row for row in full_rows if row.forced]
                for snapshot in snapshots:
                    row = self._predict_from_canonical(
                        snapshot.canonical,
                        gcd_phase=snapshot.gcd_phase,
                        gcd_step=snapshot.reference_row.gcd_step,
                        max_history=history_limit,
                        history_markers=snapshot.history_markers,
                    )
                    rows.append(
                        replace(
                            row,
                            reference_action_key=snapshot.reference_row.action_key,
                        )
                    )
                results.append(
                    self._build_result(
                        rows,
                        history_limit=history_limit,
                        is_history_ablation=True,
                    )
                )
        finally:
            self.backend.configure_cache(self.config.use_kv_cache)
        return tuple(results)

    def _generate_full_trajectory(
        self,
        *,
        capture_snapshots: bool = True,
    ) -> tuple[list[ReplayRow], tuple[ReplaySnapshot, ...], object]:
        # 一条新轨迹必须从空缓存开始；历史消融会走独立的完整 forward。
        initial_timestamp = 0.0
        if self.config.initial_action and self.config.initial_time_seconds is None:
            initial_skill = self.skill_book.get(self.config.initial_action)
            initial_timestamp = (
                -float(initial_skill.cast_time)
                if initial_skill.kind.value == GCD_ACTION_KIND
                else -decision_timing().ogcd_interval_seconds
            )
        state = self._reset_for_trajectory(initial_timestamp=initial_timestamp)
        scheduler = DecisionScheduler(self._state_machine, self._state_machine.observe_at, self.scene_provider)
        action_limit = self.config.max_steps
        max_gcds = self.config.max_gcds
        end_time = _trajectory_end_time(self.config, initial_timestamp)
        if end_time is None and action_limit is None and max_gcds is None:
            end_time = state.timestamp + max(0.0, state.context["fight_remaining_seconds"])
        gcd_step = 0
        rows = []

        if self.config.initial_action:
            initial_time = self.config.initial_time_seconds
            if initial_time is None:
                initial_time = initial_timestamp
            self.scene_provider.sync_state(state)
            forced_result = self._state_machine.submit_action(
                float(initial_time),
                self.config.initial_action,
            )
            if not forced_result.accepted:
                raise RuntimeError(
                    f"initial action rejected: {self.config.initial_action} ({forced_result.reason})"
                )
            if initial_time != state.timestamp:
                state = self._state_machine.observe_at(float(initial_time))
            initial_kind = self.skill_book.get(self.config.initial_action).kind.value
            state = scheduler.advance_submitted_action(
                state, forced_result, action_kind=initial_kind, end_time=end_time,
            )
            if initial_kind == GCD_ACTION_KIND:
                gcd_step += 1
            rows.append(
                ReplayRow(
                    gcd_step=gcd_step,
                    action_key=self.config.initial_action,
                    probability=1.0,
                    top_actions=(
                        (self.config.initial_action, 0.0, 1.0, True),
                    ),
                    forced=True,
                )
            )

        snapshots: list[ReplaySnapshot] = []
        event_count = 0
        max_event_count = (
            max(
                int(action_limit or 0) * EVENT_SAFETY_MULTIPLIER,
                int(max_gcds or 0) * EVENT_SAFETY_MULTIPLIER,
                1_024,
            )
            if action_limit is not None or max_gcds is not None
            else EVENT_SAFETY_LIMIT_WITHOUT_ACTION_CAP
        )
        while True:
            if end_time is not None and state.timestamp >= end_time - EVENT_TIME_EPSILON:
                break
            if action_limit is not None and len(rows) >= action_limit:
                break
            if max_gcds is not None and gcd_step >= max_gcds:
                break
            event_count += 1
            if event_count > max_event_count:
                raise RuntimeError(
                    "autoregressive replay exceeded its event safety limit "
                    f"({max_event_count}) before reaching the requested target"
                )
            self.scene_provider.sync_state(state)
            decision_canonical = observe_live_context(self._state_machine, state)
            decision_markers = getattr(self._state_machine, "history_markers", ())
            if capture_snapshots:
                decision_markers = tuple(dict(marker) for marker in decision_markers)
            gcd_phase = is_gcd_decision(state.context["gcd_remaining_seconds"])
            try:
                row = self._predict_from_canonical(
                    decision_canonical,
                    gcd_phase=gcd_phase,
                    gcd_step=gcd_step,
                    max_history=self.config.max_history,
                    history_markers=decision_markers,
                )
            except NoLegalActionError:
                advanced = scheduler.advance_to_next_decision(state, end_time=end_time)
                if advanced is None:
                    if end_time is not None and state.timestamp >= end_time - EVENT_TIME_EPSILON:
                        break
                    raise RuntimeError("live state has no legal action and no future time event") from None
                state = advanced
                continue
            if row.action_key == OGCD_WAIT_ACTION_KEY:
                wait_seconds = gcd_request_delay(state)
                if wait_seconds <= EVENT_TIME_EPSILON:
                    raise RuntimeError("selected ogcd_wait while GCD is already ready")
                next_observation = state.timestamp + wait_seconds
                self._state_machine.record_policy_action(
                    state.timestamp,
                    OGCD_WAIT_ACTION_KEY,
                    next_observation,
                )
                state = scheduler.advance_by(state, wait_seconds, end_time=end_time)
                if capture_snapshots:
                    snapshots.append(
                        ReplaySnapshot(decision_canonical, row, gcd_phase, decision_markers)
                    )
                rows.append(row)
                continue
            selected_skill = self.skill_book.get(row.action_key)
            result = self._state_machine.submit_action(state.timestamp, row.action_key)
            if not result.accepted:
                raise RuntimeError(f"selected action rejected: {row.action_key} ({result.reason})")
            state = scheduler.advance_submitted_action(
                state, result, action_kind=selected_skill.kind.value, end_time=end_time,
            )

            if selected_skill.kind.value == GCD_ACTION_KIND:
                gcd_step += 1
            row = replace(row, gcd_step=gcd_step)
            if capture_snapshots:
                snapshots.append(
                    ReplaySnapshot(decision_canonical, row, gcd_phase, decision_markers)
                )
            rows.append(row)
        if max_gcds is not None and gcd_step < max_gcds:
            raise RuntimeError(
                "autoregressive replay did not reach requested GCD target: "
                f"{gcd_step} < {max_gcds} within "
                f"max_steps={action_limit}"
            )

        return rows, tuple(snapshots), state

    def _predict_from_canonical(
        self,
        canonical: dict[str, object],
        *,
        gcd_phase: bool,
        gcd_step: int,
        max_history: int | None,
        history_markers=(),
    ) -> ReplayRow:
        batch, action_keys = self.batcher.build_from_canonical(
            canonical,
            gcd_phase=gcd_phase,
            max_history=max_history,
            history_markers=history_markers,
        )
        raw_logits = self.backend.raw_logits(batch, action_keys)
        logits = apply_repetition_penalty(
            raw_logits,
            batch,
            self.backend.repetition,
        )[0].float()

        legal_mask = batch["action_legal_mask"][0].bool()
        legal = legal_mask.tolist()
        if not any(legal):
            raise NoLegalActionError("live state has no legal action")
        legal_logits = logits.masked_fill(~legal_mask, float("-inf"))
        order = torch.argsort(legal_logits, descending=True)
        if self.config.temperature == 0.0:
            probabilities = torch.softmax(legal_logits, dim=-1)
            selected_index = int(order[0].item())
        else:
            probabilities = torch.softmax(legal_logits / self.config.temperature, dim=-1)
            probabilities = _apply_top_p(probabilities, order, self.config.top_p)
            selected_index = int(torch.multinomial(
                probabilities, 1, generator=self._sampling_generator,
            ).item())
        if self._record_decision is not None:
            self._record_decision(
                batch, self.batcher.context_metadata, action_keys, selected_index, probabilities[selected_index],
            )

        # 每个向量只搬回主机一次，避免逐候选读取 GPU 标量。
        scores = logits.tolist()
        probs = probabilities.tolist()
        return ReplayRow(
            gcd_step=gcd_step,
            action_key=action_keys[selected_index],
            probability=probs[selected_index],
            top_actions=tuple(
                (action_keys[index], scores[index], probs[index], legal[index])
                for index in order[: self.config.top_k].tolist()
            ),
        )

    def _build_result(
        self,
        rows: list[ReplayRow],
        *,
        history_limit: int | None,
        is_history_ablation: bool = False,
        final_state=None,
    ) -> ReplayResult:
        output_gcds = max((row.gcd_step for row in rows), default=0)
        if final_state is None:
            cumulative_potency = cumulative_dot_potency = None
        else:
            cumulative_potency, cumulative_dot_potency = read_replay_cumulative_potency(final_state)
        ppg = (
            None
            if output_gcds <= 0 or cumulative_potency is None or cumulative_dot_potency is None
            else (cumulative_potency + cumulative_dot_potency) / output_gcds
        )
        return ReplayResult(
            rows=tuple(rows),
            checkpoint_path=self.config.checkpoint_path,
            scene_json_path=self.config.scene_json_path,
            device=str(self.device),
            history_limit=history_limit,
            is_history_ablation=is_history_ablation,
            backend_name=self.backend.name,
            execution_provider=self.backend.execution_provider,
            model_source_path=self.backend.source_path,
            backend_metrics=self.backend.metrics().to_dict(),
            output_gcds=output_gcds,
            cumulative_potency=cumulative_potency,
            cumulative_dot_potency=cumulative_dot_potency,
            ppg=ppg,
        )


def _create_backend(config: AutoregressiveReplayConfig) -> PolicyBackend:
    if config.backend == "onnxruntime":
        if config.onnx_package_path is None:
            raise ValueError("ONNX Runtime replay requires onnx_package_path")
        return OrtPolicyBackend(
            config.onnx_package_path,
            provider=config.ort_provider,
        )
    if config.checkpoint_path is None:
        raise ValueError("PyTorch replay requires checkpoint_path")
    return PyTorchPolicyBackend(
        config.checkpoint_path,
        device=config.device,
        use_kv_cache=config.use_kv_cache,
        precision=config.policy_precision,
    )


def _apply_top_p(
    probabilities: torch.Tensor,
    descending_order: torch.Tensor,
    top_p: float,
) -> torch.Tensor:
    """保留累计概率达到 top-p 的最小动作集合，并重新归一化。"""
    if top_p >= 1.0:
        return probabilities

    sorted_probabilities = probabilities[descending_order]
    cumulative_probabilities = torch.cumsum(sorted_probabilities, dim=-1)
    keep_sorted = torch.ones_like(sorted_probabilities, dtype=torch.bool)
    keep_sorted[1:] = cumulative_probabilities[:-1] < top_p
    kept_indices = descending_order[keep_sorted]

    filtered_probabilities = torch.zeros_like(probabilities)
    filtered_probabilities[kept_indices] = probabilities[kept_indices]
    return filtered_probabilities / filtered_probabilities.sum()
