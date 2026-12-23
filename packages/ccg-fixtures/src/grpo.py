"""共享的 GRPO 决策、输入契约与微型策略。"""

from __future__ import annotations

from ccg_contracts.context_fields import MODEL_INPUT_NAMES
from ccg_kernels.pytorch.backend import nn, torch
from ccg_training.grpo.storage import GrpoDecision

from .model import make_batch, make_data_spec, make_input_contract

_SPEC = make_data_spec(
    num_actions=3, base_state_dim=3, scene_dim=3,
    action_keys=("fire_iii", "blizzard_iii", "ogcd_wait"),
    action_to_vocab_id=(1, 2, 3), action_is_gcd=(True, True, False),
)


def make_rollout_contract():
    return make_input_contract(_SPEC)


def make_decision(*, history_length: int, scene_length: int, action_index: int, dead_positions=()) -> GrpoDecision:
    row = make_batch(_SPEC, history_length=history_length, scene_length=scene_length)
    fields = (*MODEL_INPUT_NAMES, "action_legal_mask", "action_keys", "history_action_keys")
    batch = {key: row[key] for key in fields}
    batch["history_skill_ids"] = torch.zeros((1, history_length), dtype=torch.int32)
    batch["scene_types"] = batch["scene_types"].int()
    batch["history_dead_positions"] = torch.tensor([dead_positions], dtype=torch.int64)
    batch["history_dead_mask"] = torch.ones((1, len(dead_positions)), dtype=torch.bool)
    return GrpoDecision(
        batch=batch,
        context_metadata={"history_cursor": history_length},
        action_keys=_SPEC.action_keys,
        action_index=action_index,
        old_logprob=-1.0986122886681098,
    )


class TinyPolicy(nn.Module):
    """保留生产参数路径的微型 Transformer，执行真实前向与反向更新。"""

    def __init__(self):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=4, nhead=2, dim_feedforward=8, dropout=0.0, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.scorer = nn.Linear(4, 2)

    def forward(self, inputs):
        return self.scorer(self.encoder(inputs))
