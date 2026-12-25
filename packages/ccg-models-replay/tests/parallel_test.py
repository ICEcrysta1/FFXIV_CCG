"""并行回放的合批、容量、缓存和故障退出契约。"""

from threading import get_ident

import pytest
from ccg_contracts.data_spec import DataSpec
from ccg_contracts.policy import ModelConfig
from ccg_contracts.skill_vocab import SkillVocab
from ccg_data.collator import TrainingCollator
from ccg_data.encoding.context_encoding import ContextEncoder
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.execution import move_batch
from ccg_kernels.pytorch.precision import model_dtype
from ccg_models.model import CausalPolicyModel
from ccg_models.precision import set_parameter_dtype
from ccg_models_replay import parallel
from ccg_models_replay.parallel import ParallelRollouts, TrainingPolicyBackend


class FakeEngine:
    def __init__(self, job_tag, *, capacity):
        self.capacity = capacity
        self.closed = False

    def close(self):
        self.closed = True


class FakePolicy:
    supports_batch_inference = True

    def __init__(self):
        self.batches = []
        self.cache_changes = []
        self.owner = get_ident()

    def configure_cache(self, enabled):
        assert get_ident() == self.owner
        self.cache_changes.append(enabled)

    def raw_logits(self, batch, keys):
        assert get_ident() == self.owner
        assert keys == ("a", "b")
        self.batches.append(batch)
        return batch["current_state_vectors"]


def sample(value, length=1, dead_positions=()):
    return {
        "history_skill_ids": torch.full((1, length), value, dtype=torch.int64),
        "history_mask": torch.ones((1, length), dtype=torch.bool),
        "history_dead_positions": torch.tensor([dead_positions], dtype=torch.int64),
        "history_dead_mask": torch.ones((1, len(dead_positions)), dtype=torch.bool),
        "history_state_null_mask": torch.zeros((1, length, 1), dtype=torch.bool),
        "current_state_vectors": torch.tensor([[float(value), 0.0]]),
        "history_action_keys": [["a"] * length],
        "action_keys": [["a", "b"]],
    }


@pytest.fixture
def fake_engine(monkeypatch):
    monkeypatch.setattr(parallel, "InProcessEngine", FakeEngine)


def test_bounded_parallel_batches_preserve_order_and_cache_layout(fake_engine):
    policy = FakePolicy()
    seen = []

    def inputs():
        for value in range(7):
            seen.append(value)
            yield value

    def worker(value, client, engine):
        assert get_ident() != policy.owner
        assert engine.capacity == 3
        client.configure_cache(True)
        for step in range(1 + value % 2):
            logits = client.raw_logits(sample(value, step + 1), ("a", "b"))
        return int(logits[0, 0])

    with parallel.ParallelRollouts(policy, job_tag="test", workers=3) as pool:
        results = pool.map(worker, inputs())
        assert next(results) == 0
        assert seen == [0, 1, 2]
        assert list(results) == list(range(1, 7))
        assert max(batch["history_mask"].shape[0] for batch in policy.batches) == 3
        assert policy.cache_changes == [True] * 3
    assert pool.engine.closed


def test_cache_rows_follow_survivors_until_a_client_resets(fake_engine):
    policy = FakePolicy()

    def worker(slot, client, engine):
        client.configure_cache(True)
        for step in range((4, 1, 2, 4, 3)[slot]):
            if slot == 3 and step == 3:
                client.configure_cache(True)
            client.raw_logits(sample(slot), ("a", "b"))

    with ParallelRollouts(policy, job_tag="test", workers=5) as pool:
        list(pool.map(worker, range(5)))
    first, second, third, last = [batch["_kv_cache_slots"] for batch in policy.batches]
    assert len(set(first)) == 5
    assert second == [first[0], first[2], first[3], first[4]]
    assert third == [first[0], first[3], first[4]]
    assert last[0] is first[0] and last[1] not in first
    assert policy.cache_changes == [True]


def test_each_backend_batches_its_own_trajectories(fake_engine):
    first, second = FakePolicy(), FakePolicy()

    def worker(slot, client, engine):
        client.configure_cache(True)
        for _ in range((3, 1, 2)[slot]):
            client.raw_logits(sample(slot), ("a", "b"))

    with ParallelRollouts(first, job_tag="test", workers=3) as pool:
        list(pool.map(worker, range(3), policy_factory=lambda slot: (first, second, first)[slot]))
    start, middle, end = [batch["_kv_cache_slots"] for batch in first.batches]
    assert len(start) == 2 and middle == start and end == start[:1]
    assert second.batches[0]["_kv_cache_slots"][0] not in start


def test_collation_preserves_masks_and_variable_lengths():
    batch = parallel.collate_live_batches([sample(2, 0, (0, 0)), sample(7, 3, (2,))])
    assert batch["history_mask"].tolist() == [[False] * 3, [True] * 3]
    assert batch["history_state_null_mask"][0].all()
    assert not batch["history_state_null_mask"][1].any()
    assert batch["history_action_keys"] == [[], ["a"] * 3]
    assert batch["history_dead_positions"].tolist() == [[0, 0], [2, 0]]
    assert batch["history_dead_mask"].tolist() == [[True, True], [True, False]]


def test_collation_pads_registered_model_fields_and_keeps_supervision_rows():
    first, second = sample(2, 0), sample(7, 3)
    for value in (first, second):
        width = value["history_mask"].shape[1]
        value["history_state_reset_mask"] = torch.ones((1, width, 1), dtype=torch.bool)
        value["action_legal_mask"] = torch.tensor([[True, False]])
        value["scene_vectors"] = torch.ones((1, width, 2))
        value["scene_mask"] = torch.ones((1, width), dtype=torch.bool)
    batch = parallel.collate_live_batches([first, second])
    assert not batch["history_state_reset_mask"][0].any()
    assert batch["history_state_reset_mask"][1].all()
    assert not batch["scene_mask"][0].any()
    assert batch["scene_mask"][1].all()
    assert not batch["scene_vectors"][0].any()
    assert batch["action_legal_mask"].tolist() == [[True, False], [True, False]]
    assert batch["action_keys"] == [["a", "b"], ["a", "b"]]


@pytest.mark.parametrize("failure", ["worker", "model"])
def test_failure_wakes_other_queues_and_releases_engine(failure, fake_engine):
    policy = FakePolicy()
    if failure == "model":
        def fail(*args):
            raise ValueError("model failure")
        policy.raw_logits = fail

    def worker(value, client, engine):
        if failure == "worker" and value == 1:
            raise ValueError("worker failure")
        return client.raw_logits(sample(value), ("a", "b"))

    with (
        pytest.raises(ValueError, match=f"{failure} failure"),
        parallel.ParallelRollouts(policy, job_tag="test", workers=4) as pool,
    ):
        list(pool.map(worker, range(10)))
    assert pool.engine.closed


def test_fixed_batch_backend_still_services_all_parallel_queues(fake_engine):
    policy = FakePolicy()
    policy.supports_batch_inference = False
    with parallel.ParallelRollouts(policy, job_tag="test", workers=3) as pool:
        result = list(pool.map(lambda item, client, engine: client.raw_logits(
            sample(item), ("a", "b")), range(3)))
    assert [int(row[0, 0]) for row in result] == [0, 1, 2]
    assert all(batch["history_mask"].shape[0] == 1 for batch in policy.batches)


def test_mixed_cache_modes_are_not_merged(fake_engine):
    policy = FakePolicy()
    def worker(item, client, engine):
        client.configure_cache(bool(item % 2))
        return client.raw_logits(sample(item), ("a", "b"))
    with parallel.ParallelRollouts(policy, job_tag="test", workers=2) as pool:
        assert len(list(pool.map(worker, range(2)))) == 2
    assert policy.cache_changes == [False, True]


@pytest.mark.parametrize("workers", [0, -1, True, 1.5])
def test_invalid_capacity_is_rejected(workers, fake_engine):
    with pytest.raises(ValueError):
        parallel.ParallelRollouts(FakePolicy(), job_tag="test", workers=workers)


def test_shared_shard_cache_serializes_loading_and_survives_spawn_pickle():
    import pickle
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from ccg_data.cache.compiled_cache import CompiledShardCache

    cache = CompiledShardCache(max_shards=2)
    calls = []
    barrier = Barrier(8)
    def load():
        calls.append(1)
        return [{"value": 7}]
    def worker(_):
        barrier.wait(timeout=5)
        return cache.get(("scene", 0), load)
    with ThreadPoolExecutor(max_workers=8) as executor:
        values = list(executor.map(worker, range(8)))
    assert len(calls) == 1
    assert all(value is values[0] for value in values)
    restored = pickle.loads(pickle.dumps(cache))
    assert restored.get(("scene", 0), lambda: pytest.fail("cache lost during spawn")) == values[0]
    for index in range(1, 6):
        restored.get(("scene", index), load)
    assert len(restored) == 2


def test_per_queue_policy_failure_does_not_cancel_other_audits(fake_engine):
    shared = FakePolicy()
    policies = []
    prepared = []
    def prepare(items, engine):
        assert not policies
        prepared.extend(items)
    def factory(item):
        policy = FakePolicy()
        if item == 1:
            def fail(*_args):
                raise ValueError("one audit failed")
            policy.raw_logits = fail
        policies.append(policy)
        return policy
    def run(item, policy, engine):
        assert prepared == [0, 1, 2]
        try:
            for _ in range(3):
                value = policy.raw_logits(sample(item), ("a", "b"))
            return int(value[0, 0])
        except RuntimeError as exc:
            assert "one audit failed" in str(exc)
            return "failed"
    with parallel.ParallelRollouts(shared, job_tag="test", workers=3) as pool:
        results = list(pool.map(run, range(3), prepare=prepare, policy_factory=factory, isolate_errors=True))
    assert results == [0, "failed", 2]
    assert len(policies[0].batches) == len(policies[2].batches) == 3
    assert pool.engine.closed


@pytest.mark.parametrize("use_cache", [False, True])
@pytest.mark.parametrize("precision", ["float32", "bf16"])
def test_real_model_variable_history_matches_serial(dataset, use_cache, precision):
    if precision == "bf16" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        pytest.skip("native CUDA BF16 is unavailable")
    device = torch.device("cpu" if precision == "float32" else "cuda")
    spec = DataSpec.from_dataset(dataset)
    torch.manual_seed(81)
    model = CausalPolicyModel(
        spec, ModelConfig(d_model=16, n_heads=2, n_layers=1, ff_dim=32, dropout=0),
        vocab_size=SkillVocab.build_from_job_tag(spec.job_tag).size(),
    ).eval().to(device=device)
    set_parameter_dtype(model, model_dtype(precision))
    policy = TrainingPolicyBackend(model, device=device, precision=precision)
    encoder = ContextEncoder(dataset.normalizer, dataset.schema, layout=dataset.state_layout).to(device=device)
    samples = [encoder.encode(move_batch(TrainingCollator()([dataset[index]]), device))
               for index in range(min(3, len(dataset)))]
    # 标签与训练监督字段不属于在线模型输入。
    from ccg_models_export.contracts.capacity import TENSOR_INPUT_NAMES
    live_keys = {*TENSOR_INPUT_NAMES, "action_legal_mask"}
    samples = [{key: value for key, value in sample.items() if key in live_keys} for sample in samples]
    samples = [{key: value.to(device) for key, value in sample.items()} for sample in samples]
    with torch.inference_mode():
        reference = []
        for batch in samples:
            policy.configure_cache(use_cache)
            reference.append(policy.raw_logits(batch, spec.action_keys).clone())

    def worker(item, client, engine):
        client.configure_cache(use_cache)
        # 轨迹在不同步数退出，剩余 batch 变化时不能误用已退出轨迹的 KV。
        for _ in range(item + 1):
            result = client.raw_logits(samples[item], spec.action_keys)
        return result

    with ParallelRollouts(policy, job_tag=spec.job_tag, workers=3) as pool:
        actual = list(pool.map(worker, range(len(samples))))
    for expected, result in zip(reference, actual, strict=True):
        tolerance = 2e-6 if precision == "float32" else 0.01
        torch.testing.assert_close(result, expected, atol=tolerance, rtol=tolerance * 10)


def test_self_checks_share_one_engine_and_release_after_failure(cs_backend, monkeypatch, engines):
    import main

    monkeypatch.setattr(main, "InProcessEngine", parallel.InProcessEngine)
    outputs = main.run_checks("smoke", "black_mage", queues=16)
    assert len(outputs) == 16
    assert all(output == outputs[0] for output in outputs)
    assert len(engines) == 1 and engines[0]._engine is None
    def fail(_backend):
        raise RuntimeError("self check failure")
    monkeypatch.setattr(main, "_check_smoke", fail)
    with pytest.raises(RuntimeError, match="self check failure"):
        main.run_checks("smoke", "black_mage", queues=4)
    assert len(engines) == 2 and engines[1]._engine is None
