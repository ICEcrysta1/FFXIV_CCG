"""验证技能嵌入图的标签输入。"""

from __future__ import annotations

import pytest
from ccg_models_analysis.outputs.skill_embedding import _skill_labels


def test_skill_labels_reject_empty_dataset():
    context = type("EmptyContext", (), {"dataset": []})()

    with pytest.raises(ValueError, match="dataset is empty"):
        _skill_labels(context)
