"""有界多队列回放：工作线程推进 Rust，调用线程统一执行模型合批。"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from itertools import islice
from threading import Condition

from ccg_config.project import load_root_dotenv, resolve_env_int
from ccg_contracts.context_fields import CONTEXT_FIELDS_BY_NAME
from ccg_kernels.kv_cache.prefix import KVCacheSlot
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.execution import autocast_context, move_batch
from ccg_models.repetition import prepare_repetition_penalty
from ccg_runtime.engine.backend import InProcessEngine


def replay_worker_count() -> int:
    """机器并发参数统一从根目录 .env 读取。"""
    load_root_dotenv()
    return resolve_env_int("AUTOREGRESSIVE_REPLAY_WORKERS", default=1)


def collate_live_batches(samples):
    """按独立轴右侧补齐变长场景、动作和死亡事件；固定动作保持原始顺序。"""
    if not samples:
        raise ValueError("cannot collate empty live batches")
    if any(sample.keys() != samples[0].keys() for sample in samples[1:]):
        raise ValueError("live batch fields must match across replay queues")
    if any(value.shape[0] != 1 for sample in samples for value in sample.values() if isinstance(value, torch.Tensor)):
        raise ValueError("each replay request must contain exactly one row")
    if len(samples) == 1:
        return samples[0]
    result = {}
    for key in samples[0]:
        values = [sample[key] for sample in samples]
        if isinstance(values[0], torch.Tensor):
            field = CONTEXT_FIELDS_BY_NAME.get(key)
            if field is not None and field.sequence_axis is not None:
                result[key] = torch.nn.utils.rnn.pad_sequence(
                    [value[0] for value in values], batch_first=True,
                    padding_value=field.padding_value,
                )
            else:
                result[key] = torch.cat(values, dim=0)
        else:
            result[key] = [list(value[0]) for value in values]
    return result


class TrainingPolicyBackend:
    """训练中的现有模型适配器，不加载 checkpoint 或复制模型权重。"""

    supports_batch_inference = True

    def __init__(self, model, *, device, precision, context_encoder=None):
        self.model = model
        self.input_device = device
        self.precision = precision
        self.context_encoder = context_encoder

    def configure_cache(self, enabled):
        self.model.enable_kv_cache(enabled)

    def raw_logits(self, batch, action_keys):
        if self.context_encoder is not None:
            repetition = getattr(self.model, "repetition", None)
            if repetition is not None:
                batch = prepare_repetition_penalty(batch, repetition)
            batch = self.context_encoder.encode(move_batch(batch, self.input_device, non_blocking=True))
        with autocast_context(self.input_device, self.precision):
            return self.model(batch)["logits"].float().cpu()


class _PolicyClient:
    """单轨迹推理句柄；工作线程不直接访问模型可变缓存。"""

    def __init__(self, coordinator, slot, backend):
        self._coordinator = coordinator
        self._slot = slot
        self._backend = backend
        self._cache = None

    def __getattr__(self, name):
        return getattr(self._backend, name)

    def configure_cache(self, enabled):
        self._cache = KVCacheSlot() if enabled else None

    def raw_logits(self, batch, action_keys):
        return self._coordinator.request(self, batch, tuple(action_keys))


class _InferenceCoordinator:
    def __init__(self, count, *, isolate_errors=False):
        self.condition = Condition()
        self.active = set(range(count))
        self.pending = {}
        self.failure = None
        self.cache_backend = None
        self.cache_enabled = False
        self.isolate_errors = isolate_errors

    def request(self, client, batch, keys):
        future = Future()
        with self.condition:
            if self.failure is not None:
                raise RuntimeError("parallel replay cancelled") from self.failure
            if client._slot in self.pending:
                raise RuntimeError("a replay queue already has an inference request")
            self.pending[client._slot] = (client, batch, keys, future)
            self.condition.notify_all()
        return future.result()

    def finish(self, slot):
        with self.condition:
            self.active.remove(slot)
            self.condition.notify_all()

    def abort(self, exc):
        with self.condition:
            if self.failure is None:
                self.failure = exc
            for _, _, _, future in self.pending.values():
                if not future.done():
                    future.set_exception(RuntimeError("parallel replay cancelled"))
            self.pending.clear()
            self.condition.notify_all()

    def serve(self):
        """只有存活轨迹全部到达决策点才合批，结果不依赖线程到达顺序。"""
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.failure is not None or
                                        not self.active or self.active == self.pending.keys())
                if self.failure is not None:
                    raise self.failure
                if not self.active:
                    return
                requests = [self.pending.pop(slot) for slot in sorted(self.active)]
            try:
                self._infer(requests)
            except BaseException as exc:
                for _, _, _, future in requests:
                    if not future.done():
                        failure = RuntimeError("parallel inference failed")
                        failure.__cause__ = exc
                        future.set_exception(failure)
                self.abort(exc)
                raise

    def _infer(self, requests):
        # 固定 batch=1 的部署包保留契约，状态机仍可跨队列并行。
        groups = {}
        for request in requests:
            client = request[0]
            backend = client._backend
            key = (id(backend), client._cache is not None) if backend.supports_batch_inference else client._slot
            groups.setdefault(key, []).append(request)
        for group in groups.values():
            try:
                self._infer_group(group)
            except Exception as exc:
                if not self.isolate_errors:
                    raise
                self.cache_backend = None
                # 验收任务各自写失败报告，不因一条轨迹失败跳过其他验收。
                for _, _, _, future in group:
                    if future.done():
                        continue
                    failure = RuntimeError(f"parallel inference failed: {exc}")
                    failure.__cause__ = exc
                    future.set_exception(failure)

    def _infer_group(self, group):
        backend = group[0][0]._backend
        enabled = group[0][0]._cache is not None
        keys = group[0][2]
        if any(request[2] != keys for request in group):
            raise ValueError("parallel replay action order mismatch")
        batch = collate_live_batches([request[1] for request in group])
        with torch.inference_mode():
            if backend is not self.cache_backend or enabled != self.cache_enabled:
                backend.configure_cache(enabled)
                self.cache_backend, self.cache_enabled = backend, enabled
            if enabled:
                batch = {**batch, "_kv_cache_slots": [client._cache for client, *_ in group]}
            logits = backend.raw_logits(batch, keys)
        if logits.ndim != 2 or logits.shape[0] != len(group):
            raise ValueError("parallel backend returned an invalid logits batch")
        # 先切好所有行再唤醒工作线程，避免切片与下一轮 CPU 原料构建交错。
        for (_, _, _, future), row in zip(group, logits.split(1), strict=True):
            future.set_result(row)


class ParallelRollouts:
    """每批最多 workers 条轨迹、一个共享引擎和一个模型；失败时唤醒所有等待者。"""

    def __init__(self, backend, *, job_tag, workers=None):
        self.workers = replay_worker_count() if workers is None else workers
        if isinstance(self.workers, bool) or not isinstance(self.workers, int) or self.workers < 1:
            raise ValueError("workers must be a positive integer")
        self.backend = backend
        self.engine = InProcessEngine(job_tag, capacity=self.workers)
        self._closed = False

    def map(self, worker, items, *, prepare=None, policy_factory=None, isolate_errors=False):
        """worker(item, policy, engine)；输入与输出有序，在途及完成结果均有上限。"""
        if self._closed:
            raise RuntimeError("parallel replay is closed")
        iterator = iter(items)
        with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="replay") as executor:
            while chunk := list(islice(iterator, self.workers)):
                # 准备阶段也复用本引擎；回放队列尚未占用容量，可并行补齐缓存。
                if prepare is not None:
                    prepare(chunk, self.engine)
                policies = [self.backend if policy_factory is None else policy_factory(item) for item in chunk]
                coordinator = _InferenceCoordinator(len(chunk), isolate_errors=isolate_errors)

                def run(slot, item, coordinator=coordinator, policies=policies):
                    try:
                        with torch.inference_mode():
                            return worker(item, _PolicyClient(coordinator, slot, policies[slot]), self.engine)
                    except BaseException as exc:
                        coordinator.abort(exc)
                        raise
                    finally:
                        coordinator.finish(slot)

                futures = [executor.submit(run, slot, item) for slot, item in enumerate(chunk)]
                try:
                    coordinator.serve()
                    while futures:
                        yield futures.pop(0).result()
                except BaseException as exc:
                    coordinator.abort(exc)
                    raise

    def close(self):
        if not self._closed:
            self._closed = True
            self.engine.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
