"""微型因果模型的输入契约、权重与张量测试夹具。"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from ccg_config.versions import (
    NORMALIZER_CONTRACT_VERSION,
)
from ccg_contracts.data_spec import DataSpec
from ccg_contracts.output import SKILL_STATE_FIELDS
from ccg_contracts.policy import ModelConfig
from ccg_contracts.repetition import RepetitionConfig
from ccg_contracts.schema import (
    SceneWindowSchema,
    StateFeatureGroup,
    StateFeatureLayout,
    TrainingSchema,
)
from ccg_contracts.skill_vocab import SkillVocab
from ccg_data.encoding.normalization import NormalizerConfig
from ccg_data.encoding.normalizer import Normalizer
from ccg_kernels.pytorch.backend import nn, torch
from ccg_kernels.pytorch.serialization import write_pt
from ccg_kernels.rope.position_encoding import RotaryPositionEncoding
from ccg_models.input_contract import ModelInputContract


def make_data_spec(**overrides) -> DataSpec:
    values = {
        "job_tag": "black_mage",
        "num_actions": 2,
        "base_state_dim": 4,
        "scene_dim": 4,
        "skill_feature_dim": 2,
        "num_scene_types": 1,
        "action_keys": ("first", "second"),
        "skill_feature_names": ("kind", "potency"),
        "action_to_vocab_id": (1, 2),
        "action_is_gcd": (True, True),
    }
    values.update(overrides)
    values.setdefault("state_dim", values["base_state_dim"] + 2 * len(SKILL_STATE_FIELDS) * values["num_actions"])
    return DataSpec(**values)


def make_state_groups(base_groups, action_keys=("first", "second")):
    """小型测试契约显式保留基础列与两段完整技能列。"""
    return (
        *(StateFeatureGroup(key, f"{key}_feature_keys", tuple(keys), "anchored_delta")
          for key, keys in base_groups.items()),
        StateFeatureGroup("skill_state", "skill_state_feature_keys",
                          tuple(f"{snapshot}.{key}.{field}" for snapshot in ("previous_action_after", "request_state")
                                for key in action_keys for field in SKILL_STATE_FIELDS),
                          "absolute_numeric"),
    )


def make_batch(data_spec=None, *, batch_size=1, history_length=2, scene_length=1,
               dtype=torch.float32) -> dict[str, object]:
    spec = data_spec or make_data_spec()
    return {
        "history_skill_ids": torch.ones((batch_size, history_length), dtype=torch.long),
        "history_skill_features": torch.zeros((batch_size, history_length, spec.skill_feature_dim), dtype=dtype),
        "history_state_vectors": torch.zeros((batch_size, history_length, spec.state_dim), dtype=dtype),
        "history_state_null_mask": torch.zeros((batch_size, history_length, spec.base_state_dim), dtype=torch.bool),
        "history_state_reset_mask": (torch.arange(history_length).reshape(1, -1, 1) == 0).expand(batch_size, -1, spec.base_state_dim),
        "history_mask": torch.ones((batch_size, history_length), dtype=torch.bool),
        "history_dead_positions": torch.empty((batch_size, 0), dtype=torch.long),
        "history_dead_mask": torch.empty((batch_size, 0), dtype=torch.bool),
        "current_state_vectors": torch.zeros((batch_size, spec.state_dim), dtype=dtype),
        "current_state_null_mask": torch.zeros((batch_size, spec.base_state_dim), dtype=torch.bool),
        "current_state_reset_mask": torch.full((batch_size, spec.base_state_dim), history_length == 0, dtype=torch.bool),
        "scene_vectors": torch.zeros((batch_size, scene_length, spec.scene_dim), dtype=dtype),
        "scene_types": torch.zeros((batch_size, scene_length), dtype=torch.long),
        "scene_mask": torch.ones((batch_size, scene_length), dtype=torch.bool),
        "action_legal_mask": torch.ones((batch_size, spec.num_actions), dtype=torch.bool),
        "action_values": torch.ones((batch_size, spec.num_actions), dtype=dtype),
        "action_keys": [list(spec.action_keys) for _ in range(batch_size)],
        "history_action_keys": [[spec.action_keys[0]] * history_length for _ in range(batch_size)],
        "label_index": torch.zeros((batch_size,), dtype=torch.long),
        "label_action_key": [spec.action_keys[0]] * batch_size,
    }


def make_input_contract(data_spec=None, *, vocab_size=None) -> ModelInputContract:
    spec = data_spec or make_data_spec()
    if spec.scene_dim and spec.scene_dim < 3:
        raise ValueError("scene test contract requires the three time fields")
    keys = ("start_offset_seconds", "end_offset_seconds", "duration_seconds",
            *(f"feature_{index}" for index in range(max(0, spec.scene_dim - 3))))
    windows = () if not spec.scene_dim else (SceneWindowSchema.from_feature_keys(
        context_key="targetable_window_context", feature_keys=keys, scene_type_id=0,
    ),)
    schema = TrainingSchema(scene_context_mode="absolute",
                            scene_windows=windows,
                            state_groups=make_state_groups({"player_state": (
                                "request_state.time_seconds",
                                *(f"field_{index}" for index in range(1, spec.base_state_dim)),
                            )}, spec.action_keys),
                            state_snapshots=("previous_action_after", "request_state"),
                            skill_history_fields=("kind", "potency"))
    normalizer = Normalizer.from_contract({
        "version": NORMALIZER_CONTRACT_VERSION, "job_tag": spec.job_tag,
        "config": asdict(NormalizerConfig()), "resource_limits": {}, "status_limits": {},
        "resource_time_fields": (),
        "skill_charge_limits": {key: 1 if key == "ogcd_wait" else 2 for key in spec.action_keys},
    })
    normalizer.register_schema(schema)
    vocab_size = vocab_size or max(spec.action_to_vocab_id) + 1
    vocab = SkillVocab.from_entries([(1000 + row, row) for row in range(1, vocab_size)])
    return ModelInputContract.from_training(data_spec=spec, schema=schema, normalizer=normalizer, skill_vocab=vocab)


def make_checkpoint(data_spec=None, config=None, *, model_state_dict=None) -> dict[str, object]:
    spec = data_spec or make_data_spec()
    config = config or ModelConfig(d_model=8, n_layers=1, n_heads=2,
                                  num_kv_heads=1, ff_dim=16, dropout=0.0)
    embedding = (model_state_dict or {}).get("input_encoder.skill_embed.weight")
    vocab_size = None if embedding is None else int(embedding.shape[0])
    return {"model_config": asdict(config), "data_spec": asdict(spec),
            "input_contract": make_input_contract(spec, vocab_size=vocab_size).to_dict(),
            "model_state_dict": {} if model_state_dict is None else model_state_dict,
            "training_precision": "float32", "training_parameter_precision": "float32"}


def write_small_checkpoint(
    path: Path, *, activation: str = "gelu",
    qk_norm_scale: float = 1.2, logit_softcap: float = 15.0,
) -> tuple[DataSpec, ModelInputContract]:
    """生成带完整输入契约和可区分权重的 checkpoint。"""
    from ccg_models.model import CausalPolicyModel

    data_spec = DataSpec(
        job_tag="black_mage",
        num_actions=3,
        base_state_dim=3,
        state_dim=21,
        scene_dim=3,
        skill_feature_dim=2,
        num_scene_types=4,
        action_keys=("fire_iii", "fire_iv", "blizzard_iii"),
        action_to_vocab_id=(2, 4, 1),
        action_is_gcd=(True, True, True),
        skill_feature_names=("potency", "cast_time.seconds"),
    )
    config = ModelConfig(
        d_model=16,
        n_layers=2,
        n_heads=2,
        ff_dim=32,
        dropout=0.0,
        context_capacity=12,
        history_reset_keep=4,
        transformer_activation=activation,
        qk_norm_scale=qk_norm_scale,
        logit_softcap=logit_softcap,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20260813)
        model = CausalPolicyModel(data_spec, config, vocab_size=8).eval()
        # 模拟训练后的四路混合。
        with torch.no_grad():
            # 保存独立头训练后的值，恢复时不得重新拷贝输入 embedding。
            model.output_head.weight[0].add_(0.125)
            for index, module in enumerate(model.encoder.residual_mix):
                module.scale.copy_(torch.tensor([.2, .4, .3]))
                module.base.add_(torch.linspace(-.6, .5, 24) * (index + 1))
    normalizer = Normalizer()
    normalizer.configure_job_resources("black_mage")
    scene_windows = tuple(
        SceneWindowSchema.from_feature_keys(
            context_key=f"scene_{scene_type_id}",
            feature_keys=(
                "start_offset_seconds",
                "end_offset_seconds",
                "duration_seconds",
            ),
            scene_type_id=scene_type_id,
        )
        for scene_type_id in range(data_spec.num_scene_types)
    )
    input_contract = ModelInputContract.from_training(
        skill_vocab=SkillVocab.from_entries([(1000 + row, row) for row in range(1, 8)]),
        data_spec=data_spec,
        schema=TrainingSchema(
            scene_context_mode="absolute",
            scene_windows=scene_windows,
            state_groups=make_state_groups({
                "player_state": (
                    "previous_action_after.time_seconds",
                    "request_state.time_seconds",
                    "request_state.mp",
                )
            }, data_spec.action_keys),
            state_snapshots=("previous_action_after", "request_state"),
            skill_history_fields=("skill_key",),
        ),
        normalizer=normalizer,
    )
    write_pt(
        path,
        {
            "data_spec": asdict(data_spec),
            "input_contract": input_contract.to_dict(),
            "model_config": asdict(config),
            "model_variant": "artzip",
            "run_config": {"repetition": asdict(RepetitionConfig())},
            "training_precision": "float32",
            "training_parameter_precision": "float32",
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": {"sentinel": torch.tensor(1)},
            "scheduler_state_dict": {"sentinel": torch.tensor(2)},
        },
    )
    return data_spec, input_contract


def make_state_layout(actions=("ice", "fire", "wait")):
    return StateFeatureLayout(
        make_state_groups({"player_state": ("previous_action_after.mp", "request_state.time_seconds")}, actions),
        ("previous_action_after", "request_state"), actions,
    )


def make_kv_model(
    *,
    activation: str = "gelu",
    n_heads: int = 2,
    num_kv_heads: int = 1,
    qk_norm_scale: float = 1.2,
):
    from ccg_models.model import CausalPolicyModel

    data_spec = make_data_spec(
        num_actions=3,
        base_state_dim=3, state_dim=9,
        scene_dim=2,
        skill_feature_dim=2,
        num_scene_types=1,
        action_to_vocab_id=(1, 2, 3), action_keys=("fire_iii", "fire_iv", "blizzard_iii"),
        action_is_gcd=(True, True, True),
        skill_feature_names=("potency", "cast_time.seconds"),
    )
    model = CausalPolicyModel(
        data_spec,
        ModelConfig(
            d_model=16,
            n_layers=2,
            n_heads=n_heads,
            num_kv_heads=num_kv_heads,
            qk_norm_scale=qk_norm_scale,
            ff_dim=32,
            dropout=0.0,
            transformer_activation=activation,
        ),
        vocab_size=8,
    )
    return model.eval()


def make_kv_batch(history_length: int, *, current_state_offset: float = 0.0, changed_history: bool = False):
    history_features = torch.arange(history_length * 2, dtype=torch.float32).reshape(
        1, history_length, 2
    )
    history_states = torch.arange(history_length * 3, dtype=torch.float32).reshape(
        1, history_length, 3
    )
    if changed_history and history_length:
        history_features[:, 0, 0] += 100.0
    current_state = torch.tensor([[0.1 + current_state_offset, 0.2, 0.3]])
    history_resets = torch.zeros_like(history_states, dtype=torch.bool)
    history_resets[:, :1] = True
    return {
        "history_skill_ids": torch.ones((1, history_length), dtype=torch.long),
        "history_skill_features": history_features,
        "history_state_vectors": torch.cat((history_states, torch.zeros((1, history_length, 6))), dim=-1),
        "history_state_null_mask": torch.zeros(
            (1, history_length, 3), dtype=torch.bool
        ),
        "history_state_reset_mask": history_resets,
        "history_dead_positions": torch.empty((1, 0), dtype=torch.long),
        "history_dead_mask": torch.zeros((1, 0), dtype=torch.bool),
        "history_mask": torch.ones((1, history_length), dtype=torch.bool),
        "current_state_vectors": torch.cat((current_state, torch.zeros((1, 6))), dim=-1),
        "current_state_null_mask": torch.zeros((1, 3), dtype=torch.bool),
        "current_state_reset_mask": torch.full_like(current_state, history_length == 0, dtype=torch.bool),
        "action_legal_mask": torch.ones((1, 3), dtype=torch.bool),
        "scene_vectors": torch.tensor([[[0.25, 0.5], [0.75, 1.0]]]),
        "scene_types": torch.zeros((1, 2), dtype=torch.long),
        "scene_mask": torch.ones((1, 2), dtype=torch.bool),
    }


def attach_rope(encoder):
    """让直接构造的底层 encoder 使用生产模型的 RoPE 边界。"""
    encoder.rotary_position_encoding = RotaryPositionEncoding(
        encoder.layers[0].self_attn.head_dim
    )
    return encoder


def make_encoder_spec() -> DataSpec:
    return make_data_spec(
        base_state_dim=3, scene_dim=2, skill_feature_dim=1,
        action_keys=("fire_iii", "fire_iv"), skill_feature_names=("potency",),
    )


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(1.0))

    def forward(self, batch):
        count = batch["label_index"].shape[0]
        logits = torch.stack(
            (self.bias.expand(count), torch.zeros_like(self.bias).expand(count)),
            dim=1,
        )
        loss = nn.functional.cross_entropy(logits, batch["label_index"])
        predictions = logits.argmax(dim=-1)
        top_indices = logits.topk(2, dim=-1).indices
        return {
            "logits": logits,
            "loss": loss,
            "top1_accuracy": (predictions == batch["label_index"]).float().mean(),
            "top3_accuracy": (
                (top_indices == batch["label_index"].unsqueeze(-1)).any(dim=-1).float().mean()
            ),
        }


def make_training_dataset(job_tag: str = "black_mage", *, actions=("a", "b")):
    class FakeDataset:
        def __init__(self):
            spec = make_data_spec(job_tag=job_tag, num_actions=len(actions), base_state_dim=3,
                                  scene_dim=3, skill_feature_dim=1, action_keys=tuple(actions),
                                  action_to_vocab_id=tuple(range(1, len(actions) + 1)),
                                  action_is_gcd=(True,) * len(actions), skill_feature_names=("potency",))
            self.__dict__.update(asdict(spec))
            contract = make_input_contract(spec)
            self.schema = contract.schema
            self.normalizer = contract.create_normalizer()
            self.state_layout = self.schema.state_layout(spec.action_keys)

        def __len__(self):
            return 2

        def supervision_windows(self):
            return []

    return FakeDataset()
