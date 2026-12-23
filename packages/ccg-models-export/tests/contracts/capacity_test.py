"""固定容量、动态切片与张量填充测试。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from ccg_contracts.context_fields import MODEL_INPUT_FIELDS
from ccg_kernels.pytorch.backend import torch
from ccg_models_export.contracts import capacity as tensor_contract_module
from ccg_models_export.contracts.capacity import (
    CapacityContract,
    make_inputs,
    slice_dynamic_inputs,
)

from tests.training._causal_fixtures import (
    make_data_spec,
    make_input_contract,
)


def test_capacity_contract_rejects_invalid_or_oversized_layout():
    with pytest.raises(ValueError, match="context_capacity"):
        CapacityContract(0).validate()
    contract = CapacityContract(20)
    contract.validate()
    assert contract.total_token_count == 20
    assert contract.scene_capacity == 19
    assert contract.history_capacity == 9
    assert contract.dead_capacity == 19
    assert CapacityContract(1024).total_token_count == 1024
    assert CapacityContract.from_dict(contract.to_dict()) == contract
    old_layout = dict(contract.to_dict(), scene_capacity=3, history_capacity=8)
    with pytest.raises(ValueError, match="fields"):
        CapacityContract.from_dict(old_layout)


@pytest.mark.parametrize(("field", "value", "message"), (
    ("history_tokens_per_action", 1, "two tokens per action"),
    ("capacity_unit", "actions", "represent tokens"),
    ("token_order", "scene, (skill_i, state_i)*H, current_state", "token order"),
    ("total_token_count", 12, "total token count"),
))
def test_capacity_contract_rejects_old_fusion_or_wrong_token_semantics(field, value, message):
    payload = CapacityContract(20).to_dict()
    payload[field] = value
    with pytest.raises(ValueError, match=message):
        CapacityContract.from_dict(payload)


@pytest.mark.parametrize("history_valid", [0, 2])
def test_zero_padding_fill_clears_all_padding_dtypes(history_valid):
    data_spec = SimpleNamespace(
        scene_dim=2,
        num_scene_types=4,
        skill_feature_dim=3,
        base_state_dim=5,
        state_dim=17,
        num_actions=2,
        action_keys=("first", "second"),
    )
    contract = CapacityContract(12)
    layout = make_input_contract(make_data_spec(base_state_dim=5)).schema.state_layout(("first", "second"))
    values = make_inputs(
        data_spec,
        contract,
        state_layout=layout,
        vocab_size=8,
        scene_valid=1,
        history_valid=history_valid,
        dtype=torch.float32,
        seed=17,
        padding_fill="zero",
    )

    assert torch.count_nonzero(values[0][:, 1:]) == 0
    assert torch.count_nonzero(values[1][:, 1:]) == 0
    assert torch.count_nonzero(values[3][:, history_valid:]) == 0
    assert torch.count_nonzero(values[4][:, history_valid:]) == 0
    assert torch.count_nonzero(values[5][:, history_valid:]) == 0
    assert values[6][:, history_valid:].all()
    assert not values[10][:, history_valid:].any()
    assert torch.count_nonzero(values[0][:, :1]) > 0
    if history_valid:
        assert torch.count_nonzero(values[3][:, :history_valid]) > 0
    non_time = [index for index, key in enumerate(layout.base_feature_keys)
                if key.rsplit(".", 1)[-1] != "time_seconds"]
    assert not values[10][..., non_time].any()
    assert not values[11][..., non_time].any()

    # 两个原始轴各自都未越界，也不能同时消耗超过统一预算的有效 token。
    with pytest.raises(ValueError, match="shared context_capacity"):
        make_inputs(
            data_spec, contract, vocab_size=8, scene_valid=contract.scene_capacity,
            state_layout=make_input_contract(make_data_spec(base_state_dim=5)).schema.state_layout(("first", "second")),
            history_valid=1, dtype=torch.float32, seed=17,
        )


def test_dynamic_slice_and_padding_follow_fields_when_input_order_changes(monkeypatch):
    """输入次序变化时，历史 reset 等序列字段仍按各自轴裁剪和补位。"""
    spec = SimpleNamespace(scene_dim=2, num_scene_types=4, skill_feature_dim=3, base_state_dim=5, state_dim=17, num_actions=2,
                           action_keys=("first", "second"))
    inputs = make_inputs(spec, CapacityContract(12), vocab_size=8,
                         state_layout=make_input_contract(make_data_spec(base_state_dim=5)).schema.state_layout(("first", "second")),
                         scene_valid=1, history_valid=2, dead_valid=2, dtype=torch.float32, seed=17)
    fields = tuple(reversed(MODEL_INPUT_FIELDS))
    monkeypatch.setattr(tensor_contract_module, "MODEL_INPUT_FIELDS", fields)
    inputs = tuple(reversed(inputs))
    sliced = dict(zip((field.name for field in fields), slice_dynamic_inputs(
        inputs, scene_valid=1, history_valid=2, dead_valid=2,
    ), strict=True))
    assert sliced["scene_vectors"].shape == (1, 1, 2)
    assert sliced["history_state_vectors"].shape == (1, 2, 17)
    assert sliced["history_state_reset_mask"].shape == (1, 2, 5)
    assert sliced["current_state_vectors"].shape == (1, 17)
    assert sliced["history_dead_positions"].shape == (1, 2)
    assert sliced["history_dead_mask"].tolist() == [[True, True]]
    padded = dict(zip((field.name for field in fields), tensor_contract_module.fill_padding_values(
        inputs, scene_valid=1, history_valid=2, dead_valid=2, value=7.0,
    ), strict=True))
    assert (padded["scene_vectors"][:, 1:] == 7).all()
    assert (padded["history_state_vectors"][:, 2:] == 7).all()
    assert padded["history_state_null_mask"][:, 2:].all()
    assert not padded["history_state_reset_mask"][:, 2:].any()
    assert not padded["history_mask"][:, 2:].any()
    assert not padded["scene_mask"][:, 1:].any()
    assert not padded["history_dead_mask"][:, 2:].any()
    assert not padded["history_dead_positions"][:, 2:].any()
