"""普通回放的多场景入口，共用单模型、共享引擎及有界缓存。"""

from itertools import chain
from operator import attrgetter

from ccg_contracts.action_space import ActionSpace
from ccg_kernels.pytorch.backend import torch

from .cache import ReplayCacheStore
from .parallel import ParallelRollouts
from .replay import (
    AutoregressiveReplay,
    AutoregressiveReplaySession,
    _create_backend,
)


def run_replays(configs, *, backend=None, workers=None, history_limits=None):
    """按输入顺序产生结果；只保留一个有界批次，允许调用方及时写出报告。"""
    iterator = iter(configs)
    first = next(iterator, None)
    if first is None:
        return
    policy = _create_backend(first) if backend is None else backend
    policy_signature = attrgetter(
        "checkpoint_path", "backend", "onnx_package_path", "device", "policy_precision", "ort_provider",
    )
    signature = policy_signature(first)
    seed = torch.initial_seed()

    def run(item, client, engine):
        index, config = item
        with AutoregressiveReplaySession(config, backend=client, cache_store=cache, engine=engine) as session:
            replay = AutoregressiveReplay(config, session=session, sampling_seed=(seed + index) % (2**64))
            return replay.run() if history_limits is None else replay.run_history_ablation(history_limits)

    with ParallelRollouts(policy, job_tag=policy.data_spec.job_tag, workers=workers) as pool:
        cache = ReplayCacheStore(max_shards=first.cache_max_shards, max_readers=pool.workers)
        def prepare(items, engine):
            for _, config in items:
                if policy_signature(config) != signature:
                    raise ValueError("parallel replays must use the same policy backend and checkpoint")
            cache.prepare(
                [config for _, config in items], job_tag=policy.data_spec.job_tag,
                normalizer=policy.input_contract.create_normalizer(), engine=engine, workers=pool.workers,
                expected_action_space=ActionSpace.from_data_spec(policy.data_spec),
                expected_skill_vocab=policy.input_contract.create_skill_vocab(),
            )
        yield from pool.map(run, enumerate(chain((first,), iterator)), prepare=prepare)
