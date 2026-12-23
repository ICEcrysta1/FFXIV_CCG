"""模型字段的逻辑维度与形状。"""

from __future__ import annotations

from ccg_contracts.context_fields import MODEL_INPUT_FIELDS, tensor_dimensions

from tests.training._causal_fixtures import make_data_spec


def test_model_fields_share_combined_values_and_base_mask_dimensions():
    spec = make_data_spec(base_state_dim=80, num_actions=25,
                          action_keys=tuple(f"action_{i}" for i in range(25)),
                          action_to_vocab_id=tuple(range(1, 26)), action_is_gcd=(True,) * 25)
    dimensions = tensor_dimensions(spec, batch=2, history=3, scene=4)
    fields = {field.name: field for field in MODEL_INPUT_FIELDS}
    assert len(fields) == 14
    assert fields["history_dead_positions"].axes == ("batch", "dead")
    assert fields["history_dead_positions"].dtype == "index"
    assert fields["history_dead_mask"].axes == ("batch", "dead")
    assert fields["history_dead_mask"].dtype == "bool"
    assert fields["history_state_vectors"].resolve_shape(dimensions) == (2, 3, 230)
    assert fields["history_state_null_mask"].resolve_shape(dimensions) == (2, 3, 80)
    assert fields["current_state_reset_mask"].resolve_shape(dimensions) == (2, 80)
