"""raw JSON 直接编译最终 cache 的测试。"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Lock
from types import SimpleNamespace

import pytest
from ccg_config.json_br import write_json_br
from ccg_contracts.action_space import ActionSpace
from ccg_contracts.skill_vocab import SkillVocab
from ccg_data.cache.compiled_cache import (
    cache_path_for_source,
    load_compiled_cache_for_source,
)
from ccg_data.cache.prepared_sources import select_prepared_training_sources
from ccg_data.encoding.normalizer import Normalizer
from ccg_fflogs_convert.cache import compiler, writer
from ccg_fflogs_convert.cache.compiler import (
    precompile_raw_training_caches,
    prepare_training_caches,
)
from ccg_fflogs_convert.training.replay_samples import build_training_samples
from ccg_fixtures import scene_cache as fixtures
from ccg_fixtures.scene import build_test_scene_context, targetable_window_token
from ccg_fixtures.scene_cache import _cache_with_inactive_vocab
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.serialization import safe_torch_load, write_pt

scene_cache = fixtures.scene_cache


def test_training_conversion_fills_failed_paths_in_the_same_encounter(tmp_path, monkeypatch):
    root = tmp_path / "raw"
    training = [root / name for name in ("FRU", "M5S")]
    held_out = root / "VAL" / "FRU"
    for directory in [*training, held_out]:
        directory.mkdir(parents=True)
        for index in range(3):
            (directory / f"{index}.json.br").touch()
    rounds = []

    def compile_round(paths, **_kwargs):
        rounds.append(paths)
        return [path for path in paths if path.name != "0.json.br"]

    monkeypatch.setattr(compiler, "_compile_missing_sources", compile_round)
    train = prepare_training_caches(
        root, max_files=4, job_tag="black_mage",
        int_dtype="int32", float_dtype="float32", cache_dir=tmp_path / ".cache",
    )
    assert train == [directory / f"{index}.json.br" for directory in training for index in (2, 1)]
    assert [len(paths) for paths in rounds] == [4, 2]
    assert all(path.parent != held_out for paths in rounds for path in paths)


def test_training_quota_counts_existing_cache_before_compiling(tmp_path, monkeypatch):
    root = tmp_path / "raw"
    train = [root / "FRU" / f"{index}.json.br" for index in range(4)]
    for source in train:
        source.parent.mkdir(parents=True, exist_ok=True)
        source.touch()
    cached = {train[0]}
    monkeypatch.setattr(compiler.ConversionCacheInventory, "is_current", lambda _, path: path in cached)
    calls = []

    def compile_round(paths, **_kwargs):
        calls.append(paths)
        return [path for path in paths if path == train[3]]

    monkeypatch.setattr(compiler, "_compile_missing_sources", compile_round)
    options = {
        "max_files": 2, "job_tag": "black_mage",
        "int_dtype": "int32", "float_dtype": "float32", "cache_dir": tmp_path / ".cache",
    }
    assert prepare_training_caches(root, **options) == [train[3], train[0]]
    assert calls == [[train[1]], [train[3]]]

    cached.add(train[2])
    calls.clear()
    assert prepare_training_caches(root, **options) == [train[0], train[2]]
    assert calls == []


def test_training_shortage_reports_exhausted_bucket(tmp_path, monkeypatch):
    root = tmp_path / "raw"
    low = [root / "FRU" / "00-10" / f"train_{index}.json.br" for index in range(3)]
    high = [root / "FRU" / "90-100" / f"train_{index}.json.br" for index in range(3)]
    for source in low + high:
        source.parent.mkdir(parents=True, exist_ok=True)
        source.touch()

    attempted = []

    def compile_round(paths, **_kwargs):
        attempted.extend(paths)
        return [path for path in paths if path in high]

    monkeypatch.setattr(compiler, "_compile_missing_sources", compile_round)
    with pytest.raises(ValueError, match=r"FRU/00-10: required=2 valid=0 missing=2"):
        prepare_training_caches(
            root, max_files=4, job_tag="black_mage",
            int_dtype="int32", float_dtype="float32", cache_dir=tmp_path / ".cache",
        )

    assert set(attempted) == set(low + [high[0], high[2]])


def test_default_training_conversion_accepts_single_training_source(tmp_path, monkeypatch):
    root = tmp_path / "raw"
    source = root / "FRU" / "00-10" / "train.json.br"
    source.parent.mkdir(parents=True)
    source.touch()
    monkeypatch.setattr(compiler, "_compile_missing_sources", lambda paths, **_kwargs: paths)
    assert prepare_training_caches(
        root, max_files=1, job_tag="black_mage", int_dtype="int32", float_dtype="float32",
        cache_dir=tmp_path / ".cache",
    ) == [source]


@pytest.mark.parametrize(("options", "message"), [
    ({"max_workers": 101}, "100"),
    ({"shard_size": 0}, "shard_size must be a positive integer"),
    ({"downtime_gap_seconds": float("nan")}, "downtime gap must be finite and non-negative"),
    ({"downtime_gap_seconds": float("inf")}, "downtime gap must be finite and non-negative"),
    ({"downtime_gap_seconds": -1}, "downtime gap must be finite and non-negative"),
])
def test_precompile_rejects_invalid_options_before_loading_conversion(tmp_path, monkeypatch, options, message):
    def reject_work(*_args, **_kwargs):
        pytest.fail("无效转换参数不得读取转换配置或创建引擎")

    monkeypatch.setattr(compiler, "build_conversion_config_dependencies", reject_work)
    monkeypatch.setattr(compiler, "InProcessEngine", reject_work)
    with pytest.raises(ValueError, match=message):
        precompile_raw_training_caches(
            [tmp_path / "fight.json.br"], job_tag="black_mage",
            normalizer=SimpleNamespace(ensure_job_resources=reject_work),
            int_dtype="int32", float_dtype="float32", cache_dir=tmp_path / ".cache",
            **options,
        )


@pytest.mark.parametrize("replace_during", [None, "convert", "write", "publish"])
def test_raw_cache_compiler_only_writes_compiled_cache(
    cs_backend, tmp_path, monkeypatch, replace_during,
):
    fight_payload = {
        "fight_id": "raw_cache_demo",
        "job_tag": "black_mage",
        "player": "Tester",
        "encounter": "Demo",
        "duration": 10.0,
        "scene_context": build_test_scene_context(
            targetable_tokens=[
                targetable_window_token(0.0, 10.0, targetable=True, segment_kind="combat"),
            ],
        ),
        "actions": [
            {
                "time_offset": 0.0,
                "time_gap": 0.0,
                "action_key": "fire_iii",
                "fight_remaining": 10.0,
                "anchor": "combat",
            }
        ],
    }
    training_payload = build_training_samples(cs_backend, fight_payload)
    raw_path = tmp_path / "raw" / "FRU" / "00-10" / "demo.json.br"
    raw_path.parent.mkdir(parents=True)
    write_json_br(raw_path, {})
    raw_before = raw_path.read_bytes()

    cache_dir = tmp_path / ".cache"
    manifest = cache_path_for_source(cache_dir, raw_path)
    shard = manifest.with_name(f"{manifest.stem}.shard-00000.pt")

    def replace_source():
        replacement = raw_path.with_suffix(".new")
        replacement.write_bytes(b'{"new":true}')
        replacement.replace(raw_path)

    def convert(path, **kwargs):
        if replace_during == "convert":
            replace_source()
        return training_payload, {}

    monkeypatch.setattr(compiler, "convert_raw_file", convert)
    manifest.parent.mkdir(parents=True)
    manifest.write_bytes(b"previous manifest")
    shard.write_bytes(b"previous shard")
    tail = manifest.with_name(f"{manifest.stem}.shard-00001.pt")
    tail.write_bytes(b"previous tail")
    if replace_during == "write":
        def save_and_replace(path, payload):
            write_pt(path, payload)
            if path.name == shard.name:
                replace_source()

        monkeypatch.setattr(writer, "write_pt", save_and_replace)
    if replace_during == "publish":
        replace = Path.replace

        def publish_and_replace(path, target):
            result = replace(path, target)
            if target == shard and path.name == shard.name:
                replace_source()
            return result

        monkeypatch.setattr(Path, "replace", publish_and_replace)

    valid_paths = precompile_raw_training_caches(
        [raw_path],
        job_tag="black_mage",
        expected_action_space=ActionSpace.from_job_tag("black_mage"),
        normalizer=Normalizer(),
        int_dtype=torch.int32,
        float_dtype=torch.float32,
        cache_dir=cache_dir,
        shard_size=1,
        max_workers=1,
    )

    if replace_during:
        assert raw_path.read_bytes() == b'{"new":true}'
        assert valid_paths == []
        assert set(manifest.parent.iterdir()) == {manifest, shard, tail}
        assert tail.read_bytes() == b"previous tail"
        assert manifest.read_bytes() == b"previous manifest"
        assert shard.read_bytes() == b"previous shard"
        return
    assert valid_paths == [raw_path]
    assert not tail.exists()
    assert raw_path.read_bytes() == raw_before
    assert manifest.parent == cache_dir / "FRU" / "00-10"
    assert manifest.is_file()
    from ccg_fflogs_convert.cache.config_dependencies import (
        build_conversion_config_dependencies,
    )
    from ccg_fflogs_convert.config import DEFAULT_DOWNTIME_GAP_SECONDS

    stored = safe_torch_load(manifest)
    assert isinstance(stored["schema"], dict)
    assert stored["config_dependencies"] == build_conversion_config_dependencies(
        "black_mage", downtime_gap_seconds=DEFAULT_DOWNTIME_GAP_SECONDS,
    )
    assert isinstance(stored["config_dependencies"]["convert_fflogs.movement_detection"], dict)
    assert list(manifest.parent.glob("*.shard-*.pt"))
    assert not list(cache_dir.glob("*.compiled.pt"))
    monkeypatch.setattr(
        "ccg_fflogs_convert.cache.compiler.convert_raw_file",
        lambda *_args, **_kwargs: pytest.fail("有效缓存不应重新转换"),
    )
    assert precompile_raw_training_caches(
        [raw_path], job_tag="black_mage", normalizer=Normalizer(),
        int_dtype=torch.int32, float_dtype=torch.float32,
        cache_dir=cache_dir, shard_size=1, max_workers=1,
    ) == [raw_path]
    # primary 候选 z.json.br 没有缓存；现有 demo PT 已满足配额，不应编译 z.json.br。
    write_json_br(raw_path.parent / "z.json.br", {})
    assert prepare_training_caches(
        tmp_path / "raw", max_files=1, job_tag="black_mage",
        int_dtype=torch.int32, float_dtype=torch.float32,
        cache_dir=cache_dir, shard_size=1, max_workers=1,
    ) == [raw_path]
    assert select_prepared_training_sources(
        tmp_path / "raw",
        max_files=1, job_tag="black_mage",
        int_dtype=torch.int32, float_dtype=torch.float32,
        cache_dir=cache_dir, shard_size=1,
    ) == [raw_path]
    explicit_source = tmp_path / "raw" / "EX4" / "90-100" / "explicit.json.br"
    explicit_source.parent.mkdir(parents=True)
    explicit_source.touch()

    def convert_explicit(path, **_kwargs):
        assert path == explicit_source
        return training_payload, {}

    monkeypatch.setattr(compiler, "convert_raw_file", convert_explicit)
    assert precompile_raw_training_caches(
        [explicit_source], job_tag="black_mage", normalizer=Normalizer(),
        int_dtype=torch.int32, float_dtype=torch.float32,
        cache_dir=cache_dir, shard_size=1, max_workers=1,
    ) == [explicit_source]
    assert cache_path_for_source(cache_dir, explicit_source).is_file()
    assert manifest.is_file()
    read_normalizer = Normalizer()
    read_normalizer.ensure_job_resources("black_mage")
    reader = load_compiled_cache_for_source(
        raw_path,
        expected_action_space=ActionSpace.from_job_tag("black_mage"),
        normalizer=read_normalizer,
        int_dtype=torch.int32,
        float_dtype=torch.float32,
        cache_dir=cache_dir,
        shard_size=1,
    )
    assert reader.num_samples == 1
    sample = reader.sample(0)
    assert float(sample["scene_vectors"][:, :3].max().item()) == 10.0
    assert sample["current_state_abs_values"].dtype == torch.float32
    assert float(sample["current_state_abs_values"].max()) >= 10000.0
    write_json_br(raw_path, {"changed": True})
    assert load_compiled_cache_for_source(
        raw_path, cache_dir=cache_dir, normalizer=Normalizer(),
        expected_action_space=ActionSpace.from_job_tag("black_mage"),
        int_dtype=torch.int32, float_dtype=torch.float32, shard_size=1,
    ) is None


def test_parallel_cache_compile_bounds_tasks_shares_engine_and_continues_after_failure(tmp_path, monkeypatch, caplog):
    bad_path = tmp_path / "bad.json.br"
    good_path = tmp_path / "good.json.br"
    write_json_br(bad_path, {})
    write_json_br(good_path, {})
    later_path = tmp_path / "later.json.br"
    write_json_br(later_path, {})
    barrier = Barrier(2)
    lock = Lock()
    engines = []
    pools = []
    started = []
    waiting_counts = []

    class Engine:
        def __init__(self, job_tag, *, capacity):
            assert job_tag == "black_mage"
            assert capacity == 2
            self.closed = False
            engines.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.closed = True

    def fake_worker(source_path, *, engine, **_options):
        assert engine is engines[0]
        assert not engine.closed
        with lock:
            started.append(source_path)
        if source_path != later_path:
            barrier.wait(timeout=10)
        if source_path.name == "bad.json.br":
            raise ValueError("invalid raw JSON fixture")
        return 1, 1

    class ProcessPool:
        """只替代进程执行器，保持正式入口的有界调度与失败处理。"""

        def __init__(self, *, engine, job_tag, max_processes):
            assert engine is engines[0]
            assert job_tag == "black_mage"
            assert max_processes == 2
            self.engine = engine
            self.executor = ThreadPoolExecutor(max_workers=max_processes)
            self.closed = False
            pools.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.executor.shutdown(wait=True)
            self.closed = True

        def submit(self, compile_source, path):
            assert not self.closed
            return self.executor.submit(compile_source, path, engine=self.engine)

    actual_wait = compiler.wait

    def track_wait(futures, **kwargs):
        waiting_counts.append(len(futures))
        return actual_wait(futures, **kwargs)

    monkeypatch.setattr(compiler, "InProcessEngine", Engine)
    monkeypatch.setattr(compiler, "ProcessCompilePool", ProcessPool)
    monkeypatch.setattr(compiler, "_compile_raw_source_worker", fake_worker)
    monkeypatch.setattr(compiler.os, "sched_getaffinity", lambda _pid: {0, 1})
    monkeypatch.setattr(compiler, "wait", track_wait)
    monkeypatch.setattr(compiler.ConversionCacheInventory, "is_current",
                        lambda _inventory, path: path in started)
    with caplog.at_level("ERROR"):
        valid_paths = precompile_raw_training_caches(
            [bad_path, good_path, later_path, good_path],
            job_tag="black_mage",
            normalizer=Normalizer(),
            int_dtype=torch.int32,
            float_dtype=torch.float32,
            cache_dir=tmp_path / ".cache",
            max_workers=2,
        )

    assert valid_paths == [good_path, later_path]
    assert len(engines) == 1 and engines[0].closed
    assert len(pools) == 1 and pools[0].closed
    assert sorted(started) == sorted([bad_path, good_path, later_path])
    assert max(waiting_counts) == 2
    assert "bad.json.br" in caplog.text
    assert "跳过并继续" in caplog.text


@pytest.mark.parametrize("cpu_count,borrowed_capacity,expected_workers,expected_processes", [
    (0, None, 5, 1),
    (2, None, 5, 2),
    (8, 3, 3, 3),
])
def test_process_count_is_cpu_bounded_without_changing_inflight_limit(
    tmp_path, monkeypatch, cpu_count, borrowed_capacity, expected_workers, expected_processes,
):
    sources = [tmp_path / f"fight{index}.json.br" for index in range(6)]
    for source in sources:
        write_json_br(source, {})
    engines = []
    pools = []
    waiting_counts = []

    class Engine:
        def __init__(self, job_tag, *, capacity):
            self.job_tag = job_tag
            self.capacity = capacity
            self.closed = False
            engines.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.closed = True

    class ProcessPool:
        def __init__(self, *, engine, job_tag, max_processes):
            assert engine is engines[0] and job_tag == "black_mage"
            assert max_processes == expected_processes
            self.closed = False
            pools.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.closed = True

        def submit(self, compile_source, path):
            assert not engines[0].closed and not self.closed
            future = Future()
            future.set_result((0, 0))
            return future

    actual_wait = compiler.wait

    def track_wait(futures, **kwargs):
        waiting_counts.append(len(futures))
        return actual_wait(futures, **kwargs)

    borrowed = Engine("black_mage", capacity=borrowed_capacity) if borrowed_capacity else None
    monkeypatch.setattr(compiler, "InProcessEngine", Engine)
    monkeypatch.setattr(compiler, "ProcessCompilePool", ProcessPool)
    monkeypatch.setattr(compiler.os, "sched_getaffinity", lambda _pid: set(range(cpu_count)))
    monkeypatch.setattr(compiler, "wait", track_wait)
    assert precompile_raw_training_caches(
        sources, job_tag="black_mage", normalizer=Normalizer(),
        int_dtype="int32", float_dtype="float32", cache_dir=tmp_path / ".cache",
        max_workers=5, engine=borrowed,
    ) == []
    assert len(engines) == len(pools) == 1
    assert engines[0].capacity == expected_workers
    assert engines[0].closed is (borrowed is None)
    assert pools[0].closed
    assert max(waiting_counts) == expected_workers


def test_valid_cache_does_not_start_engine(tmp_path, monkeypatch):
    from ccg_fflogs_convert.cache import inventory

    source = tmp_path / "fight.json.br"
    monkeypatch.setattr(inventory, "load_compiled_cache_for_source", lambda *_args, **_kwargs:
                        SimpleNamespace(num_samples=3, job_tag="black_mage", shard_paths=(), validate_shards=lambda: None))

    def unexpected_engine(*_args, **_kwargs):
        pytest.fail("有效缓存不应启动引擎")

    monkeypatch.setattr(compiler, "InProcessEngine", unexpected_engine)
    monkeypatch.setattr(compiler, "ProcessCompilePool", unexpected_engine)
    assert precompile_raw_training_caches(
        [source], job_tag="black_mage", normalizer=Normalizer(),
        int_dtype="int32", float_dtype="float32", cache_dir=tmp_path / ".cache", max_workers=2,
    ) == [source]


def test_real_process_cache_compile_matches_serial_and_keeps_full_history(tmp_path, monkeypatch, cs_backend):
    """从压缩日志到最终 PT 走正式入口，逐项比较共享引擎的并发与串行结果。"""
    from dataclasses import asdict, is_dataclass

    from ccg_runtime.engine.backend import InProcessEngine

    sources = []
    for index in range(4):
        source = tmp_path / "raw" / f"fight{index}.json.br"
        write_json_br(source, {
            "source_id": 10, "report_code": f"REPORT{index}", "fight_id": index + 1,
            "events": [
                {"type": "cast", "sourceID": 10, "timestamp": 1000 + step * (5000 - 100 * index),
                 "abilityGameID": 152 if step % 2 == 0 else 154}
                for step in range(6 + index * 2)
            ],
        })
        sources.append(source)
    engines = []
    queues = []

    class TrackedEngine(InProcessEngine):
        def __init__(self, job_tag, *, capacity):
            super().__init__(job_tag, capacity=capacity)
            engines.append(self)

        def __exit__(self, *args):
            assert self.active_count == 0
            return super().__exit__(*args)

    actual_build_backend = InProcessEngine.create_backend

    def create_backend(self, **kwargs):
        assert kwargs["max_history"] is None
        assert self is engines[-1]
        backend = actual_build_backend(self, **kwargs)
        queues.append(backend)
        return backend

    monkeypatch.setattr(compiler, "InProcessEngine", TrackedEngine)
    monkeypatch.setattr(TrackedEngine, "create_backend", create_backend)
    cache_dirs = [tmp_path / name for name in ("serial", "two_processes", "four_processes")]
    monkeypatch.setattr(compiler.os, "sched_getaffinity", lambda _pid: set(range(4)))
    for workers, cache_dir in zip((1, 2, 4), cache_dirs):
        assert precompile_raw_training_caches(
            sources, job_tag="black_mage", normalizer=Normalizer(),
            int_dtype=torch.int32, float_dtype=torch.float32, cache_dir=cache_dir,
            max_workers=workers, shard_size=4,
        ) == sources
    assert len(engines) == 3 and len(queues) == 12
    assert [engine.capacity for engine in engines] == [1, 2, 4]
    assert all(engine._engine is None for engine in engines)

    def assert_equal(left, right):
        if isinstance(left, torch.Tensor):
            assert left.dtype == right.dtype and left.shape == right.shape
            assert torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))
        elif is_dataclass(left):
            assert_equal(asdict(left), asdict(right))
        elif isinstance(left, dict):
            assert left.keys() == right.keys()
            for key in left:
                assert_equal(left[key], right[key])
        elif isinstance(left, (list, tuple)):
            assert len(left) == len(right)
            for a, b in zip(left, right):
                assert_equal(a, b)
        else:
            assert left == right

    for source in sources:
        manifests = [cache_path_for_source(root, source) for root in cache_dirs]
        payloads = [safe_torch_load(path) for path in manifests]
        assert payloads[0]["num_samples"] >= 6
        for payload in payloads[1:]:
            assert_equal(payloads[0], payload)
        for shard in payloads[0]["shard_files"]:
            shards = [safe_torch_load(path.parent / shard) for path in manifests]
            for shard_payload in shards[1:]:
                assert_equal(shards[0], shard_payload)


def test_real_raw_cache_reused_across_windows_and_random_crops(tmp_path, monkeypatch, cs_backend):
    """同一真实 raw source 只编译一次，读取参数变化仅改变视窗与重锚编码。"""
    from random import Random

    from ccg_data.collator import TrainingCollator
    from ccg_data.dataset import TrainingDataset
    from ccg_data.encoding.context_encoding import ContextEncoder
    from ccg_data.encoding.history_window import (
        history_window_length,
        scene_window_end_times,
    )

    source = tmp_path / "raw" / "reuse.json.br"
    write_json_br(source, {
        "source_id": 10, "report_code": "REUSE", "fight_id": 1,
        "events": [
            {"type": "cast", "sourceID": 10, "timestamp": 1000 + step * 5000,
             "abilityGameID": 152 if step % 2 == 0 else 154}
            for step in range(12)
        ],
    })
    normalizer = Normalizer()
    normalizer.ensure_job_resources("black_mage")
    actions = ActionSpace.from_job_tag("black_mage")
    cache_dir = tmp_path / "cache"
    compile_args = {
        "job_tag": "black_mage", "normalizer": normalizer, "expected_action_space": actions,
        "int_dtype": torch.int32, "float_dtype": torch.float32,
        "cache_dir": cache_dir, "shard_size": 4, "max_workers": 1,
    }
    assert precompile_raw_training_caches([source], **compile_args) == [source]
    manifest = cache_path_for_source(cache_dir, source)
    saved_bytes = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in cache_dir.rglob("*.pt")}
    monkeypatch.setattr(compiler, "_compile_raw_source_worker", lambda *_a, **_kw: pytest.fail("读侧参数变化不应重新编译"))
    monkeypatch.setattr(compiler, "InProcessEngine", lambda *_a, **_kw: pytest.fail("有效缓存不应创建转换引擎"))
    signatures = []
    window_lengths = []
    for capacity, keep, crop in ((3, 1, False), (5, 2, False), (5, 3, True), (300, 8, True)):
        assert precompile_raw_training_caches([source], **compile_args) == [source]
        dataset = TrainingDataset(
            [source], expected_action_space=actions, normalizer=normalizer, job_tag="black_mage",
            int_dtype=torch.int32, float_dtype=torch.float32, cache_dir=cache_dir,
            compiled_cache_shard_size=4, context_capacity=2 * capacity + 6, history_reset_keep=keep,
        )
        reader = dataset._readers[0]
        signatures.append(safe_torch_load(manifest, map_location="meta")["cache_signature"])
        total = reader.sample(len(dataset) - 1)["history_length"]
        sample = dataset[len(dataset) - 1]
        # 总预算窗口由完整前缀决定，不能受 DataLoader 的随机或批量读取顺序影响。
        order = [len(dataset) - 1, 0, min(2, len(dataset) - 1), len(dataset) - 1]
        separate = [dataset[index] for index in order]
        together = dataset.__getitems__(order)
        assert [(row["history_end"], row["history_length"]) for row in separate] == [
            (row["history_end"], row["history_length"]) for row in together
        ]
        time_index = dataset.state_layout.request_time_index
        expected = history_window_length(
            total, 2 * capacity + 6, keep,
            request_times=reader.history_bank["state_abs_values"][1:, time_index].tolist(),
            scene_end_times=scene_window_end_times(sample["scene_abs_values"], sample["scene_types"], dataset.schema),
            current_request_time=float(sample["current_state_abs_values"][time_index]),
        )
        assert sample["history_length"] == expected
        batch = TrainingCollator(
            index_dtype=torch.int64,
            history_truncation_enabled=crop, history_truncation_probability=1.0,
            history_min_recent=1, rng=Random(7),
        )([sample])
        actual = batch["history_lengths"].item()
        assert 1 <= actual <= expected
        if crop and expected > 1:
            assert actual < expected
        window_lengths.append(actual)
        layout = dataset.schema.state_layout(actions.action_keys)
        keys = layout.base_feature_keys
        time_index = keys.index("request_state.time_seconds")
        encoded = ContextEncoder(normalizer, dataset.schema, layout=layout).encode(batch)
        assert encoded["history_state_vectors"][0, 0, time_index].item() == 0.0
        assert encoded["history_state_reset_mask"][0, 0, time_index]
        torch.testing.assert_close(encoded["current_state_vectors"][0, time_index],
                                   sample["current_state_delta_values"][time_index] / normalizer.time_scale)
    assert all(signature == signatures[0] for signature in signatures)
    assert len(set(window_lengths)) > 1
    assert {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in cache_dir.rglob("*.pt")} == saved_bytes


def test_scene_execution_view_survives_real_compiled_cache_roundtrip(tmp_path, monkeypatch, cs_backend):
    """实际转换、分片落盘和恢复后，同一动作时间读取相同状态及冻结技能表。"""
    import math
    from copy import deepcopy

    from ccg_fixtures.scene import forced_movement_window_token
    from ccg_kernels.pytorch.backend import torch
    from ccg_runtime.scene.state import (
        SceneFactScheduler,
        SceneStateLookup,
        rewrite_scene_player_state,
    )

    scene = build_test_scene_context(
        targetable_tokens=[targetable_window_token(0, 610, targetable=True, segment_kind="combat_final")],
        forced_movement_tokens=[forced_movement_window_token(600.004, 603.007)],
    )
    original_scene = deepcopy(scene)
    cs_backend.init(initial_timestamp=0.0, max_history=None, actual_base_gcd=2.435125)
    actions = [(0.0, "blizzard_iii"), (599.9, "swiftcast"), (600.004, "fire_iii")]
    payload = build_training_samples(cs_backend, {
        "fight_id": "scene_fp64_roundtrip", "job_tag": "black_mage", "duration": 610.0, "gcd_time": 2.435125,
        "scene_context": scene,
        "actions": [{"time_offset": timestamp, "request_time_offset": timestamp,
                     "action_key": key, "time_gap": 0.0} for timestamp, key in actions],
    })
    assert payload["fight_scene_context"] == original_scene
    source = tmp_path / "raw" / "scene.json.br"
    write_json_br(source, {"fixture": "scene_fp64_roundtrip"})
    monkeypatch.setattr(compiler, "convert_raw_file", lambda *_args, **_kwargs: (payload, {}))
    normalizer = Normalizer()
    normalizer.ensure_job_resources("black_mage")
    action_space = ActionSpace.from_job_tag("black_mage")
    cache_args = {
        "cache_dir": tmp_path / "cache", "normalizer": normalizer,
        "expected_action_space": action_space, "int_dtype": torch.int32,
        "float_dtype": torch.float32, "shard_size": 4,
    }
    assert precompile_raw_training_caches([source], job_tag="black_mage", max_workers=1, **cache_args) == [source]
    reader = load_compiled_cache_for_source(source, **cache_args)
    assert reader is not None
    timeline = safe_torch_load(cache_path_for_source(cache_args["cache_dir"], source))["timeline"]
    cs_backend.init(initial_timestamp=0.0, max_history=None, actual_base_gcd=timeline["base_gcd"])
    assert timeline["base_gcd"] == 2.435125
    assert reader.sample(1)["metadata"]["time_offset"] == 599.9
    assert reader.sample(2)["metadata"]["time_offset"] == 600.004
    first_sample = reader.sample(0)
    values, types = timeline["scene"], first_sample["scene_types"]
    assert values.dtype == torch.float64 and values.float().equal(first_sample["scene_vectors"])
    restored = SceneFactScheduler({
        window.context_key: {
            "feature_keys": list(window.feature_keys),
            "tokens": [
                row[:len(window.feature_keys)]
                for row, kind in zip(values.tolist(), types.tolist(), strict=True)
                if kind == window.scene_type_id
            ],
        }
        for window in reader.schema.scene_windows
    })
    expected = SceneStateLookup(original_scene)
    start, end = expected.movement_windows[0]
    for timestamp in (600.004, math.nextafter(start, -math.inf), start,
                      math.nextafter(start, math.inf), math.nextafter(end, -math.inf), end):
        assert restored.state_at(timestamp) == expected.state_at(timestamp)
    assert restored.lookup.facts() == expected.facts()
    assert [row["source_step"] for row in payload["samples"]] == [1, 2, 3]
    for (timestamp, key), sample in zip(actions, payload["samples"], strict=True):
        restored.sync_through(cs_backend, timestamp)
        current = cs_backend.observe_at(timestamp, format="vector").context
        current = rewrite_scene_player_state(current, scene_state_at=restored.state_at)
        for field in ("current_state_context", "skill_history_context", "state_history_context"):
            assert current[field] == sample["context"][field]
        assert cs_backend.submit_action(timestamp, key).accepted


def test_model_cache_rejects_inactive_row_drift_before_recompiling(scene_cache, monkeypatch):
    from ccg_data.cache.compiled_cache import (
        CompiledShardCache,
        load_compiled_cache,
    )

    source, cache_dir, saved_vocab = _cache_with_inactive_vocab(scene_cache)
    path = cache_path_for_source(cache_dir, source)
    payload = safe_torch_load(path)
    entries = list(saved_vocab)
    entries[-2], entries[-1] = (entries[-2][0], entries[-1][1]), (entries[-1][0], entries[-2][1])
    changed = SkillVocab.from_entries(entries)
    payload["vocab_signature"] = tuple(changed)
    write_pt(path, payload)
    actions = ActionSpace.from_job_tag("black_mage")
    # 输出动作、词表行数和 bank 形状都相同，完整 raw-id 映射仍然必须一致。
    assert load_compiled_cache(path, signature=payload["cache_signature"], expected_action_space=actions,
                               expected_skill_vocab=saved_vocab, shard_cache=CompiledShardCache(1)) is None
    before = {p: p.read_bytes() for p in cache_dir.rglob("*.pt")}
    monkeypatch.setattr(ActionSpace, "from_job_tag_with_vocab", lambda _job: (actions, changed))
    monkeypatch.setattr(compiler, "InProcessEngine", lambda *_a, **_kw: pytest.fail("词表不匹配时不启动引擎"))
    with pytest.raises(ValueError, match="cache compilation skill vocab mismatch.*raw_skill_id=900001"):
        compiler.precompile_raw_training_caches(
            [source], job_tag="black_mage", normalizer=Normalizer(), expected_action_space=actions,
            expected_skill_vocab=saved_vocab, cache_dir=cache_dir, shard_size=768,
            int_dtype=torch.int32, float_dtype=torch.float32,
        )
    assert before == {p: p.read_bytes() for p in cache_dir.rglob("*.pt")}


def test_conversion_quota_rejects_stale_config_before_counting_cached_sources(scene_cache, monkeypatch):
    root, cache_dir, create = scene_cache
    stale = create("FRU/90-100/stale.json.br")
    current = create("FRU/90-100/current.json.br")
    expected = {"movement": {"speed": 0.5}}
    for source, speed in ((stale, 0.6), (current, 0.5)):
        artifact = cache_path_for_source(cache_dir, source)
        payload = safe_torch_load(artifact)
        payload["config_dependencies"] = {"movement": {"speed": speed}}
        write_pt(artifact, payload)
    monkeypatch.setattr(compiler, "build_conversion_config_dependencies", lambda *_a, **_kw: expected)
    monkeypatch.setattr(compiler, "_compile_missing_sources", lambda *_a, **_kw: pytest.fail("同组有效缓存已满足配额"))
    assert compiler.prepare_training_caches(
        root, max_files=1, job_tag="black_mage", int_dtype=torch.int32,
        float_dtype=torch.float32, cache_dir=cache_dir, shard_size=768,
    ) == [current]


def test_conversion_rebuilds_corrupt_shard_after_inventory_hit(scene_cache, monkeypatch):
    _, cache_dir, create = scene_cache
    source = create("FRU/90-100/corrupt-shard.json.br")
    manifest = cache_path_for_source(cache_dir, source)
    payload = safe_torch_load(manifest)
    payload["config_dependencies"] = {"movement": {"speed": 0.5}}
    write_pt(manifest, payload)
    shard = manifest.parent / payload["shard_files"][0]
    valid_bytes = shard.read_bytes()
    monkeypatch.setattr(compiler, "build_conversion_config_dependencies", lambda *_a, **_kw: payload["config_dependencies"])
    compiled = []

    def repair(path, **_kwargs):
        compiled.append(path)
        shard.write_bytes(valid_bytes)
        return 1, 1

    monkeypatch.setattr(compiler, "_compile_raw_source_worker", repair)
    args = {
        "job_tag": "black_mage", "normalizer": Normalizer(), "cache_dir": cache_dir, "shard_size": 768,
        "int_dtype": torch.int32, "float_dtype": torch.float32,
        "engine": SimpleNamespace(job_tag="black_mage", capacity=1),
    }
    assert precompile_raw_training_caches([source], **args) == [source]
    assert compiled == []

    shard.write_bytes(b"broken shard")
    assert precompile_raw_training_caches([source], **args) == [source]
    assert compiled == [source]
    assert precompile_raw_training_caches([source], **args) == [source]
    assert compiled == [source]


def test_conversion_rebuilds_legacy_and_changed_maps_but_reuses_comment_changes(scene_cache, tmp_path, monkeypatch):
    from ccg_config.yaml import read_yaml, write_yaml

    _, cache_dir, create = scene_cache
    source = create("FRU/90-100/rebuild.json.br")
    artifact = cache_path_for_source(cache_dir, source)
    config_path = tmp_path / "conversion.yaml"
    write_yaml(config_path, {"movement": {"speed": 0.5, "gap": 1}})
    monkeypatch.setattr(compiler, "build_conversion_config_dependencies",
                        lambda *_a, **_kw: read_yaml(config_path))
    compiled = []

    def compile_worker(path, *, engine, config_dependencies, **_kwargs):
        assert engine.job_tag == "black_mage"
        payload = safe_torch_load(artifact)
        payload["config_dependencies"] = config_dependencies
        write_pt(artifact, payload)
        compiled.append(path)
        return 1, 1

    monkeypatch.setattr(compiler, "_compile_raw_source_worker", compile_worker)
    args = {"job_tag": "black_mage", "normalizer": Normalizer(), "int_dtype": torch.int32,
                "float_dtype": torch.float32, "cache_dir": cache_dir, "shard_size": 768,
                "engine": SimpleNamespace(job_tag="black_mage", capacity=1)}
    assert compiler.precompile_raw_training_caches([source], **args) == [source]
    assert compiled == [source]
    write_yaml(config_path, {"movement": {"gap": 1, "speed": 0.5}})
    with config_path.open("a", encoding="utf-8") as stream:
        stream.write("# 新注释\n")
    assert compiler.precompile_raw_training_caches([source], **args) == [source]
    assert compiled == [source]
    write_yaml(config_path, {"movement": {"speed": 0.6, "gap": 1}})
    assert compiler.precompile_raw_training_caches([source], **args) == [source]
    assert compiled == [source, source]
    payload = safe_torch_load(artifact)
    assert payload["config_dependencies"] == {"movement": {"speed": 0.6, "gap": 1}}
