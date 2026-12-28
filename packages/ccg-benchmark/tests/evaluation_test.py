"""场景以 JSON 直接加载，PPCD 先按类别求平均再加权。"""

from contextlib import contextmanager
from itertools import product
from types import SimpleNamespace

import pytest
from ccg_benchmark import evaluation
from ccg_benchmark.rollout import DecisionRequest, RolloutResult
from ccg_benchmark.suite import (
    BenchmarkCase,
    BenchmarkCategory,
    BenchmarkSuite,
    load_suite,
)
from ccg_config.json import write_json
from ccg_config.yaml import write_yaml
from ccg_fixtures.model import make_batch, make_data_spec
from ccg_kernels.pytorch.backend import torch


def _rollout_result(case, base_gcd_seconds, potency):
    pps = potency / case.duration_seconds
    return RolloutResult(base_gcd_seconds, potency, pps, pps * base_gcd_seconds, None)


@pytest.mark.parametrize("scene_context", [{}, {"forced_movement_context": None}])
def test_evaluate_averages_gcd_scores_per_scene_then_weights_categories(tmp_path, monkeypatch, scene_context):
    inputs = [("a/01", 10.0, 120.0), ("a/02", 20.0, 120.0), ("b/01", 20.0, 80.0)]
    for relative, duration, _ in inputs:
        write_json(tmp_path / f"{relative}.json", {
            "duration_seconds": duration, "scene_context": scene_context,
        })
    manifest = tmp_path / "suite.yaml"
    write_yaml(manifest, {"version": 7, "categories": [
        {"id": "a", "description": "甲", "weight": 20, "folder": "a"},
        {"id": "b", "description": "乙", "weight": 80, "folder": "b"},
    ]})

    def rollout_requests(_policy, _engine, case, *, base_gcd_seconds, encoder):
        assert encoder is None
        assert case.scene_context == scene_context
        assert case.opening_actions == () and case.prepull_seconds == 0.0
        (path, duration, potency), gcd = next(pending)
        assert (case.id, case.duration_seconds, base_gcd_seconds) == (path.rsplit("/", 1)[-1], duration, gcd)
        yield from ()
        return _rollout_result(case, gcd, potency * gcd)

    pending = product(inputs, (2.00, 2.15, 2.30, 2.45, 2.50))
    monkeypatch.setattr(evaluation, "BenchmarkBatchEncoder", lambda _policy: None)
    monkeypatch.setattr(evaluation, "rollout_requests", rollout_requests)
    policy = SimpleNamespace(data_spec=SimpleNamespace(job_tag="black_mage"), input_device=torch.device("cpu"))
    report = evaluation.evaluate(policy, load_suite(manifest), batch_size=1)

    assert report.suite_version == 7
    cases = [case for category in report.categories for case in category.cases]
    assert [case.id for case in cases] == ["01", "02", "01"]
    assert [case.ppcd for case in cases] == pytest.approx([62.796, 31.398, 20.932])
    assert [category.ppcd for category in report.categories] == pytest.approx([47.097, 20.932])
    assert report.ppcd == pytest.approx(26.165)
    assert next(pending, None) is None
    assert not list(tmp_path.rglob("*.pt"))


def test_evaluate_batches_16_independent_decisions_and_preserves_scores(monkeypatch):
    monkeypatch.setenv("BENCHMARK_BATCH_SIZE", "16")
    cases = tuple(BenchmarkCase(str(index), 10.0, {"index": index}) for index in range(18))
    gcds = (2.0, 2.5)
    suite = BenchmarkSuite(7, (
        BenchmarkCategory("a", "甲", 20, cases[:8]),
        BenchmarkCategory("b", "乙", 80, cases[8:]),
    ), gcds)
    spec = make_data_spec()
    capacities = []
    rows_per_forward = []
    handles = {}

    @contextmanager
    def open_engine(job_tag, *, capacity):
        assert job_tag == "black_mage"
        capacities.append(capacity)
        yield SimpleNamespace(capacity=capacity)

    def rollout_requests(_policy, _engine, case, *, base_gcd_seconds, encoder):
        assert torch.is_inference_mode_enabled()
        index = case.scene_context["index"] * len(gcds) + gcds.index(base_gcd_seconds)
        batch = make_batch(spec, history_length=index % 3)
        batch["current_state_vectors"][0, 0] = index
        legal = [index % 2 == 0, True]
        record_preferred = index % 3 == 0
        trajectory = object()
        handles[index] = trajectory
        for _ in range(2 if index == 0 else 1):
            selected, preferred = yield DecisionRequest(batch, legal, record_preferred, trajectory, timestamp=0.0)
            assert selected == index % 2
            assert preferred == (0 if record_preferred else None)
        return _rollout_result(case, base_gcd_seconds, 10.0 * (index + selected))

    def raw_logits(batch, *, trajectories):
        row_indices = batch["current_state_vectors"][:, 0]
        rows_per_forward.append(len(row_indices))
        assert list(trajectories) == [handles[int(index)] for index in row_indices]
        assert torch.equal(batch["history_mask"].sum(dim=1), row_indices.long() % 3)
        return torch.stack((row_indices + 1.0, row_indices), dim=1)

    def collate_model_rows(rows):
        assert torch.is_inference_mode_enabled()
        return {
            "current_state_vectors": torch.cat([row["current_state_vectors"] for row in rows]),
            "history_mask": torch.nn.utils.rnn.pad_sequence(
                [row["history_mask"][0] for row in rows], batch_first=True,
            ),
        }

    monkeypatch.setattr(evaluation, "InProcessEngine", open_engine)
    monkeypatch.setattr(evaluation, "rollout_requests", rollout_requests)
    monkeypatch.setattr(evaluation, "BenchmarkBatchEncoder", lambda _policy: SimpleNamespace(
        collate=collate_model_rows, encode=lambda batch: batch,
    ))
    policy = SimpleNamespace(data_spec=spec, raw_logits=raw_logits, input_device=torch.device("cpu"))

    serial = evaluation.evaluate(policy, suite, batch_size=1)
    assert rows_per_forward == [1] * 37
    rows_per_forward.clear()
    progress = []
    batched = evaluation.evaluate(policy, suite, on_progress=lambda completed, total: progress.append((completed, total)))

    assert capacities == [1, 16]
    assert rows_per_forward == [16, 16, 5]
    assert progress == [(completed, len(cases)) for completed in range(len(cases) + 1)]
    assert [case.id for category in batched.categories for case in category.cases] == [str(i) for i in range(18)]
    assert batched == serial
