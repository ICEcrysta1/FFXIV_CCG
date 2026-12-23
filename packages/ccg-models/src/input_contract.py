"""模型 checkpoint 的自描述输入契约。"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass

from ccg_config.versions import INPUT_CONTRACT_VERSION, require_version
from ccg_contracts.data_spec import DataSpec
from ccg_contracts.policy import HYPER_CONNECTION_CONFIG_FIELDS, ModelConfig
from ccg_contracts.schema import TrainingSchema
from ccg_contracts.skill_vocab import SkillVocab
from ccg_data.encoding.normalizer import Normalizer

BACKBONE_RESIDUAL_CONTRACT = {
    "selection": "model_config.full_attention_residuals",
    "ordinary": {
        "type": "hyper_connections",
        "position": "around_each_attention_and_ffn_sublayer",
        "hc_mult": "model_config.hc_mult",
        "hc_sinkhorn_iters": "model_config.hc_sinkhorn_iters",
        "hc_eps": "model_config.hc_eps",
        "mixing_rms_eps": 1e-20,
        "compute_dtype": "float32",
        "stream_initialization": "repeat_input_tokens",
        "initial_pre_mix": "first_stream",
        "pre_mix": "sigmoid + eps",
        "post_mix": "2 * sigmoid",
        "residual_mix": "row_softmax_then_column_then_alternating_row_column_sinkhorn",
        "pre_handoff": "next_sublayer",
        "final_collapse": "weighted_sum_last_ffn_pre_mix",
    },
    "full_attention": {
        "type": "full_attention_residual",
        "depth_sources": "initial_tokens_and_previous_sublayer_outputs",
        "hyper_connections": False,
    },
}


def residual_composition_contract(config: ModelConfig) -> dict[str, object]:
    """用已校验的模型配置描述部署时的残差结构。"""
    if config.full_attention_residuals:
        return deepcopy(BACKBONE_RESIDUAL_CONTRACT["full_attention"])
    descriptor = deepcopy(BACKBONE_RESIDUAL_CONTRACT["ordinary"])
    descriptor.update({key: getattr(config, key) for key in HYPER_CONNECTION_CONFIG_FIELDS})
    return descriptor

# 描述固定的输入结构，不作为可调运行参数；d_model 仍由保存的 model_config 提供。
# 数据 bank 的字段与时间语义由 schema 与转换版本负责，不把读取窗口加入 cache 身份。
TOKEN_ENCODING_CONTRACT = {
    "skill_state": {
        "encoding": "absolute_numeric",
        "order": "snapshot_then_saved_action_keys_then_registered_fields",
        "fields": ["available", "current_charges", "next_cooldown_seconds"],
        "scales": {
            "available": 1,
            "current_charges": "normalizer_contract.skill_charge_limits[action_key]",
            "next_cooldown_seconds": "normalizer_contract.config.duration_scale",
        },
        "projection": "shared_state_content",
        "auxiliary_masks": "base_state_only",
        "scene_execution_time": "raw_fp32_endpoints_promoted_to_double",
        "scene_state_fields": "eta_and_downtime_per_frozen_snapshot",
    },
    "skill": "E[id] + Linear(skill_features)",
    "state": "Linear(state_values) + Linear(null_mask, bias=False) + Linear(state_reset_mask, bias=False)",
    "scene": "Linear_by_scene_type(scene_values)",
    "dead": "independent_input_encoder.dead_embed[0]",
    "input_precision": {
        "values": "float32",
        "projections": "float32",
        "token_composition": "float32",
        "token_normalization": "float32",
    },
    "token_normalization": {
        "type": "RMSNorm",
        "position": "after_content_plus_role",
        "eps": 1e-5,
        "elementwise_affine": False,
        "applications": 1,
    },
    "backbone_normalization": {
        "type": "RMSNorm",
        "positions": [
            "encoder.layers[*].norm1",
            "encoder.layers[*].norm2",
            "encoder.norm",
        ],
        "eps": 1e-5,
        "elementwise_affine": False,
    },
    "backbone_residual": BACKBONE_RESIDUAL_CONTRACT,
    "swiglu_clamp": {
        "limit": "model_config.swiglu_limit",
        "up": "clamp(up, min=-limit, max=limit)",
        "gate": "clamp(gate, max=limit)_before_SiLU",
        "formula": "down(SiLU(gate) * up)",
        "compute_dtype": "float32",
        "down_input_dtype": "projection_dtype",
    },
    "attention_qk_normalization": {
        "type": "RMSNorm",
        "position": "after_RoPE_before_attention",
        "normalized_shape": "head_dim",
        "eps": None,
        "elementwise_affine": False,
        "scale": "model_config.qk_norm_scale",
        "applies_to": ["query", "key"],
        "key_cache": "normalize_new_keys_once_before_append",
    },
    "role_ids": {"scene": 0, "state": 1, "skill": 2, "dead": 3},
    "current_state_encoder": "shared_with_history_state",
    "state_snapshots": ["previous_action_after", "request_state"],
    "history_state_frozen_at": "request",
    "context_encoding": {
        "compute_dtype": "float32",
        "state": "normalized_ABS_except_time_anchors",
        "state_time": "first_visible_anchor_offset_then_raw_DELTA",
        "state_abs_time_origin": "first_visible_request_state.time_seconds",
        "unknown_recovery": "time_anchor_ABS_reset_mask",
        "delta_linear": "raw_time_delta / saved_time_scale_without_clipping",
        "reset_projection": "zero_initialized_input_encoder.state_reset_proj",
        "scene": "clip_at_state_anchor_then_stable_start_end_type_order",
        "scene_time": "first_anchor_offset_then_separate_start_end_DELTA",
        "scene_duration": "own_clipped_absolute_duration",
        "time_scale": "normalizer_contract.config.time_scale",
        "duration_scale": "normalizer_contract.config.duration_scale",
        "history_window": "shared_context_token_budget_block_reset",
        "overflow_keep": "model_config.history_reset_keep",
        "time_clipping": False,
    },
    "output_projection": {
        "type": "Linear",
        "parameter": "output_head.weight",
        "weight_shape": "[data_spec.num_actions, model_config.d_model]",
        "bias": False,
        "weight_tying": False,
        "initialization": "copy_skill_embed_rows_in_action_to_vocab_id_order",
    },
    "logit_softcap": {
        "formula": "cap * tanh(output_head(hidden).float() / cap)",
        "cap": "model_config.logit_softcap",
        "compute_dtype": "float32",
        "position": "after_output_projection_before_repetition_penalty_and_legal_mask",
    },
    "token_order": "scene, (state_i, skill_i)*H interspersed with dead at saved history boundaries, current_state",
    "death_markers": {
        "visibility": "saved_first_visible_sample_step",
        "position": "complete_actions_before_marker_in_selected_window",
        "window_boundary": "include_markers_at_both_action_boundaries",
        "order": "stable_saved_marker_order",
        "effect": "input_event_only_preserve_prior_history",
    },
    "context_capacity_unit": "tokens",
    "context_budget": "scene_tokens + history_state_tokens + history_skill_tokens + dead_tokens + current_state_token <= model.context_capacity",
    "history_reset_keep_unit": "complete_actions",
    "history_tokens_per_action": 2,
}


@dataclass(frozen=True)
class ModelInputContract:
    """描述输入字段、完整技能词表、schema 和归一化规则的不可变契约。"""

    job_tag: str
    data_spec: dict[str, object]
    schema: TrainingSchema
    normalizer_contract: dict[str, object]
    skill_vocab_entries: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        data_spec = DataSpec.from_dict(self.data_spec)
        layout = self.schema.state_layout(data_spec.action_keys)
        layout.assert_matches_data_spec(data_spec)
        Normalizer.from_contract(self.normalizer_contract).skill_state_encoding_metadata(layout)
        vocab = self.create_skill_vocab()
        if any(row >= vocab.size() for row in data_spec.action_to_vocab_id):
            raise ValueError("input contract output actions exceed the saved skill vocab")
        if "time_seconds" in self.schema.skill_history_fields:
            raise ValueError("removed skill time_seconds field; rebuild model input")
        # 真实累计统计可保存在 metadata 中，但禁止重新混入 checkpoint 的模型字段。
        model_fields = (
            *data_spec.skill_feature_names,
            *self.schema.skill_history_fields,
            *(key for group in self.schema.state_groups for key in group.feature_keys),
        )
        if any(key.rsplit(".", 1)[-1] in {"cumulative_potency", "cumulative_dot_potency"}
               for key in model_fields):
            raise ValueError("removed cumulative potency model fields; rebuild model input")

    @classmethod
    def from_training(cls, *, data_spec, schema: TrainingSchema, normalizer: Normalizer, skill_vocab: SkillVocab):
        if normalizer.configured_job_tag != data_spec.job_tag:
            raise ValueError(
                "normalizer job_tag must match training data spec: "
                f"{normalizer.configured_job_tag!r} != {data_spec.job_tag!r}"
            )
        return cls(
            job_tag=str(data_spec.job_tag),
            data_spec=asdict(data_spec),
            schema=schema,
            normalizer_contract=normalizer.normalization_contract,
            skill_vocab_entries=tuple(skill_vocab),
        )

    @classmethod
    def from_checkpoint(cls, checkpoint: Mapping[str, object]) -> ModelInputContract:
        if not isinstance(checkpoint, Mapping):
            raise TypeError("checkpoint must be a mapping")
        payload = checkpoint.get("input_contract")
        if not isinstance(payload, Mapping):
            raise TypeError("checkpoint missing input_contract")
        return cls.from_dict(payload)

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> ModelInputContract:
        if not isinstance(payload, Mapping):
            raise TypeError("input contract must be a mapping")
        require_version(payload.get("version"), INPUT_CONTRACT_VERSION, "input contract")
        if payload.get("token_encoding") != TOKEN_ENCODING_CONTRACT:
            raise ValueError("input contract token_encoding does not match the fixed token and backbone encoding")
        if not isinstance(payload.get("skill_vocab"), Mapping):
            raise TypeError("input contract missing complete skill_vocab; restore it from the original training metadata")
        skill_vocab = SkillVocab.from_dict(payload["skill_vocab"])
        job_tag = str(payload.get("job_tag", "")).strip()
        if not job_tag:
            raise ValueError("input contract job_tag must not be empty")
        data_spec = payload.get("data_spec")
        if not isinstance(data_spec, Mapping):
            raise TypeError("input contract data_spec must be a mapping")
        normalizer_contract = payload.get("normalizer")
        if not isinstance(normalizer_contract, Mapping):
            raise TypeError("input contract normalizer must be a mapping")
        normalizer = Normalizer.from_contract(normalizer_contract)
        if normalizer.configured_job_tag != job_tag:
            raise ValueError(
                "input contract normalizer job_tag mismatch: "
                f"{normalizer.configured_job_tag!r} != {job_tag!r}"
            )
        normalized_data_spec = dict(data_spec)
        try:
            normalized_data_spec = asdict(DataSpec.from_dict(normalized_data_spec))
        except (KeyError, TypeError) as exc:
            raise ValueError("input contract data_spec is missing the fixed action output mapping") from exc
        if str(normalized_data_spec.get("job_tag", "")) != job_tag:
            raise ValueError("input contract data_spec job_tag mismatch")
        return cls(
            job_tag=job_tag,
            data_spec=normalized_data_spec,
            schema=TrainingSchema.from_dict(payload.get("schema")),
            normalizer_contract=dict(normalizer_contract),
            skill_vocab_entries=tuple(skill_vocab),
        )

    def to_dict(self) -> dict[str, object]:
        """转成可直接写入 torch checkpoint 的普通 mapping。"""
        return {
            "version": INPUT_CONTRACT_VERSION,
            "token_encoding": deepcopy(TOKEN_ENCODING_CONTRACT),
            "job_tag": self.job_tag,
            "data_spec": dict(self.data_spec),
            "schema": asdict(self.schema),
            "normalizer": dict(self.normalizer_contract),
            "skill_vocab": self.create_skill_vocab().to_dict(),
        }

    def create_skill_vocab(self) -> SkillVocab:
        """恢复训练时的 embedding 行身份，不读取本机 YAML 或 policy 配置。"""
        return SkillVocab.from_entries(self.skill_vocab_entries)

    def assert_matches_embedding(self, embedding_vocab_size: int) -> None:
        expected = self.create_skill_vocab().size()
        if expected != embedding_vocab_size:
            raise ValueError(
                "checkpoint skill embedding row count differs from the saved complete skill vocab: "
                f"{embedding_vocab_size} != {expected}"
            )

    def create_normalizer(self) -> Normalizer:
        """恢复归一化器并注册 checkpoint 中的状态字段。"""
        normalizer = Normalizer.from_contract(self.normalizer_contract)
        if normalizer.configured_job_tag != self.job_tag:
            raise ValueError("input contract normalizer job_tag mismatch")
        normalizer.register_schema(self.schema)
        return normalizer

    def assert_matches_data_spec(self, data_spec) -> None:
        expected = dict(self.data_spec)
        actual = asdict(data_spec)
        if expected != actual:
            raise ValueError("checkpoint input contract and data_spec mismatch")
