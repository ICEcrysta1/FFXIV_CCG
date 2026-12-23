"""批量回放的共享引擎、缓存与并发一致性测试。"""

from dataclasses import replace
from math import log
from threading import Barrier
from types import SimpleNamespace

import pytest
from ccg_config.policy import ModelConfig
from ccg_contracts.data_spec import DataSpec
from ccg_contracts.skill_vocab import SkillVocab
from ccg_fflogs_convert.cache import compiler
from ccg_kernels.pytorch.backend import torch
from ccg_models_replay.batch_replay import run_replays
from ccg_models_replay.parallel import ParallelRollouts
from ccg_runtime.data.json_io import atomic_write_json
from ccg_runtime.engine.backend import InProcessEngine


def test_grpo_sampling_is_independent_of_worker_count(dataset, tmp_path):
    from ccg_config.repetition import RepetitionConfig
    from ccg_config.replay import AutoregressiveReplayConfig
    from ccg_models.input_contract import ModelInputContract
    from ccg_models_replay.cache import ReplayCacheStore
    from ccg_models_replay.replay import AutoregressiveReplaySession
    from ccg_training.grpo.rollout import _run_scene_rollout

    spec = DataSpec.from_dataset(dataset)
    vocab = SkillVocab.build_from_job_tag(spec.job_tag)

    class Policy:
        supports_batch_inference = True
        data_spec = spec
        input_device = torch.device("cpu")
        model_config = ModelConfig(context_capacity=12, history_reset_keep=4)
        input_contract = ModelInputContract.from_training(
            skill_vocab=vocab,
            data_spec=spec, schema=dataset.schema, normalizer=dataset.normalizer,
        )
        vocab_entries = tuple(vocab)
        repetition = RepetitionConfig()
        name = "test"
        source_path = tmp_path / "checkpoint.pt"
        execution_provider = "cpu"

        def configure_cache(self, enabled):
            assert not enabled

        def metrics(self):
            return SimpleNamespace(to_dict=dict)

        def raw_logits(self, batch, keys):
            values = torch.full_like(batch["action_legal_mask"], -20, dtype=torch.float32)
            for key, score in (("fire_iii", 1.5), ("blizzard_iii", 1.2), ("ogcd_wait", 0.8)):
                values[:, keys.index(key)] = score
            return values

    paths = sorted((tmp_path / "raw").glob("*.json"))
    config = AutoregressiveReplayConfig(
        checkpoint_path=Policy.source_path, output_path=tmp_path / "unused.md",
        scene_json_path=paths[0], cache_dir=tmp_path / ".cache",
        model_context_capacity=12, cache_shard_size=512, cache_max_shards=2,
        max_steps=None, max_duration_seconds=10, max_history=4, initial_action=None,
        temperature=1, top_p=0.95, use_kv_cache=False, device="cpu", job_tag=spec.job_tag,
    )
    cache = ReplayCacheStore(max_shards=2, max_readers=2)
    policy = Policy()

    def worker(index, client, engine):
        with AutoregressiveReplaySession(config, backend=client, cache_store=cache, engine=engine) as session:
            result, decisions = _run_scene_rollout(
                config, scene_json_path=paths[index % len(paths)],
                temperature=1, record_decisions=True, session=session, sampling_seed=120 + index,
            )
            assert decisions
            for row, decision in zip(result.rows, decisions, strict=True):
                assert decision.action_keys[decision.action_index] == row.action_key
                assert decision.old_logprob == pytest.approx(log(row.probability))
                cursor = decision.context_metadata["history_cursor"]
                assert type(cursor) is int
                assert cursor >= int(decision.batch["history_mask"].sum())
                assert not {"history_cursor", "history_window_start", "history_window_length"} & decision.batch.keys()
            return tuple(row.action_key for row in result.rows), result.ppg, tuple(d.old_logprob for d in decisions)

    with ParallelRollouts(policy, job_tag=spec.job_tag, workers=1) as pool:
        expected = list(pool.map(worker, range(6)))
        assert pool.engine.active_count == 0
    with ParallelRollouts(policy, job_tag=spec.job_tag, workers=3) as pool:
        actual = list(pool.map(worker, range(6)))
        assert pool.engine.active_count == 0
    assert actual == expected
    assert len(cache._readers) <= 2
    assert len(cache._shard_cache) <= 2
    # 普通回放入口也实际走共享队列，独立 seed 与轨迹结果不受调度顺序影响。
    serial = list(run_replays([config] * 4, backend=policy, workers=1))
    parallel = list(run_replays([config] * 4, backend=policy, workers=3))
    assert [result.rows for result in parallel] == [result.rows for result in serial]
    assert [result.ppg for result in parallel] == [result.ppg for result in serial]


def test_cold_cache_compiles_parallel_before_replays_and_ablation_reuses_engine(policy_config, monkeypatch, tmp_path, engines):
    policy, config = policy_config
    configs = []
    for index in range(3):
        source = tmp_path / "cold_raw" / f"scene{index}.json.br"
        atomic_write_json(source, {
            "source_id": 10, "report_code": f"COLD{index}", "fight_id": index + 1,
            "events": [{"type": "cast", "sourceID": 10, "timestamp": 1000 + step * 5000,
                        "abilityGameID": 152 if step % 2 == 0 else 154} for step in range(6)],
        })
        configs.append(replace(config, scene_json_path=source, cache_dir=tmp_path / "cold_cache"))
    barrier = Barrier(3)
    converted = []
    actual_build = InProcessEngine.create_backend
    def build(self, **kwargs):
        backend = actual_build(self, **kwargs)
        if len(converted) < len(configs):
            assert self is engines[0]
            converted.append(backend)
            try:
                barrier.wait(timeout=10)
            except BaseException:
                backend.close()
                raise
        return backend
    monkeypatch.setattr(InProcessEngine, "create_backend", build)
    original_logits = policy.raw_logits
    def infer(batch, keys):
        assert len(converted) == 3
        assert all(queue._closed for queue in converted)
        return original_logits(batch, keys)
    policy.raw_logits = infer
    results = list(run_replays(configs, backend=policy, workers=3))
    assert len(engines) == 1 and engines[0]._engine is None
    assert all(result.output_gcds > 0 for result in results)
    monkeypatch.setattr(compiler.ProcessCompilePool, "submit",
                        lambda *_args, **_kwargs: pytest.fail("有效缓存不应重新编译"))
    ablations = list(run_replays(configs, backend=policy, workers=3, history_limits=(0, 2)))
    assert len(engines) == 2 and engines[1]._engine is None
    assert len(ablations) == 3
    for original, variants in zip(results, ablations, strict=True):
        assert len(variants) == 3
        assert variants[0].rows == original.rows
        assert [row.reference_action_key for row in variants[1].rows] == [row.action_key for row in original.rows]
