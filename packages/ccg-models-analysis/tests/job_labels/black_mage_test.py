"""验证黑魔法师元素状态和 MP 读数。"""

from __future__ import annotations

from ccg_kernels.pytorch.backend import torch
from ccg_models_analysis.job_labels.black_mage import decision_state_labels


def test_model_analysis_decodes_mp_as_linear_0_to_10000_value(make_analysis_schema):
    layout = make_analysis_schema().state_layout(("a", "b"))

    batch = {
        "current_state_abs_values": torch.tensor([[2.0, 0.0, 5000.0, 0.0]]),
        "current_state_null_mask": torch.zeros((1, 4), dtype=torch.bool),
        "action_legal_mask": torch.tensor([[True]]),
    }

    elemental_state, mp = decision_state_labels(batch, layout)

    assert elemental_state.tolist() == ["AF2"]
    assert mp.tolist() == [5000.0]
