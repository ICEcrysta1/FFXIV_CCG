"""训练数据源读取历史行时的复制和借用语义。"""

from __future__ import annotations

from copy import deepcopy

from ccg_fflogs_convert.source.source_reader import TrainingSourceReader

from tests.helpers import build_test_history_context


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
