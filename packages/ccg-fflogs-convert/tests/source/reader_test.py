"""训练数据源读取历史行时的复制和借用语义。"""

from __future__ import annotations

from copy import deepcopy

import pytest
from ccg_fflogs_convert.source.reader import TrainingSourceReader
from ccg_fixtures.scene import (
    build_test_history_context,
)
from ccg_fixtures.training_cache import make_causal_source, make_sample_builder
from ccg_kernels.pytorch.backend import torch


def _reader(context):
    # 这里只验证读取的容器语义，无需创建无关的完整训练 schema。
    reader = TrainingSourceReader.__new__(TrainingSourceReader)
    reader._samples = [{"context": context}]
    reader._num_samples = 1
    return reader


def test_history_delta_copies_rows_by_default_and_borrows_only_on_request():
    context = build_test_history_context(3)
    original = deepcopy(context)
    reader = _reader(context)
    copied_skills, copied_states = reader.history_delta(0, 1)
    borrowed_skills, borrowed_states = reader.history_delta(0, 1, copy_rows=False)

    for source, copied, borrowed in (
        (context["skill_history_context"], copied_skills, borrowed_skills),
        (context["state_history_context"]["tokens"], copied_states, borrowed_states),
    ):
        assert type(copied) is list and type(borrowed) is list
        assert copied is not source and borrowed is not source
        assert copied == borrowed == source[1:]
        assert all(row is not source[index + 1] for index, row in enumerate(copied))
        assert all(row is source[index + 1] for index, row in enumerate(borrowed))
        copied[0]["caller_only"] = True
        borrowed.pop()
    assert context == original
    # 默认契约维持浅复制，嵌套向量仍属于源状态行。
    assert copied_states[0]["player_state"] is context["state_history_context"]["tokens"][1]["player_state"]


def test_history_length_reads_length_without_iterating_or_copying_rows():
    class LengthOnlyHistory(list):
        def __iter__(self):
            raise AssertionError("history_length must not iterate or copy history rows")

        def __getitem__(self, _key):
            raise AssertionError("history_length must not access or slice history rows")

    context = build_test_history_context(3)
    context["skill_history_context"] = LengthOnlyHistory(context["skill_history_context"])
    assert _reader(context).history_length(0) == 3


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float64])
def test_raw_reader_rejects_precision_changes_before_state_difference(dtype):
    """所有 raw 状态入口只输出 FP32，防止时间先降精度再差分。"""
    payload = make_causal_source(history_length=1)
    reader = TrainingSourceReader(payload)
    with pytest.raises(ValueError, match="require FP32"):
        reader.current_state_matrix(1, dtype=dtype)
    with pytest.raises(ValueError, match="require FP32"):
        reader.state_matrix_from_tokens(payload["samples"][1]["context"]["state_history_context"]["tokens"], dtype=dtype)


@pytest.mark.parametrize("change,error", [
    ("state_width", "state group width mismatch"),
    ("mask_width", "action_legal_mask must match"),
    ("action_order", "output action space must match"),
    ("nonfinite_value", "numeric request-time values"),
])
def test_source_rejects_invalid_current_request_contract(change, error):
    payload = make_causal_source()
    context = payload["samples"][0]["context"]
    if change == "state_width":
        context["current_state_context"]["tokens"][0]["player_state"].pop()
    elif change == "mask_width":
        context["action_legal_mask"].pop()
    elif change == "action_order":
        context["action_keys"].reverse()
    else:
        context["action_values"][0] = float("nan")
    with pytest.raises(ValueError, match=error):
        TrainingSourceReader(payload)


@pytest.mark.parametrize("contract", ["sample", "canonical"])
def test_previous_internal_training_packet_versions_are_rejected(contract):
    payload = make_causal_source()
    if contract == "sample":
        payload["sample_schema_version"] -= 1
    else:
        payload["samples"][0]["context"]["schema_version"] -= 1
    with pytest.raises(ValueError, match="unsupported.*schema version"):
        TrainingSourceReader(payload)


def test_current_state_accepts_different_previous_and_request_snapshots():
    payload = make_causal_source()
    payload["samples"][0]["context"]["current_state_context"]["tokens"][0]["player_state"] = [8000.0, 9000.0, 0.0]
    reader = TrainingSourceReader(payload)
    assert make_sample_builder(reader).build(reader, 0)["current_state_abs_values"][:2].tolist() == [8000.0, 9000.0]
