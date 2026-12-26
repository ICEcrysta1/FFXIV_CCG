"""raw JSON 转换结果的内存训练源读取器。"""

from __future__ import annotations

import math

from ccg_config.versions import (
    CANONICAL_CONTEXT_SCHEMA_VERSION,
    TRAINING_SAMPLE_SCHEMA_VERSION,
    require_version,
)
from ccg_contracts.action_space import ActionSpace
from ccg_contracts.game import load_project_config
from ccg_contracts.output import (
    STATE_SNAPSHOTS,
    STATE_VECTOR_GROUP_SCHEMAS,
    build_output_context_schema_metadata,
)
from ccg_contracts.scene import SCENE_CONTEXT_ABSOLUTE_MODE
from ccg_contracts.schema import (
    SCENE_WINDOW_ORDER,
    SceneWindowSchema,
    StateFeatureGroup,
    TrainingSchema,
    read_history_markers,
    visible_history_markers,
)
from ccg_data.encoding.state_features import (
    StateTokenTensors,
    state_token_tensors,
    validate_state_feature_keys,
)
from ccg_kernels.pytorch.backend import torch

from .skill_features import (
    SKILL_HISTORY_FIELDS,
    derive_skill_feature_names,
)


class TrainingSourceReader:
    """读取转换脚本生成的内存 training payload，不落盘中间格式。"""

    def __init__(self, payload: dict[str, object]):
        require_version(payload.get("sample_schema_version"), TRAINING_SAMPLE_SCHEMA_VERSION, "training sample schema")
        self._payload = payload
        self.base_gcd = payload.get("base_gcd")
        samples = payload.get("samples")
        if not isinstance(samples, list) or not samples:
            raise ValueError("training payload must contain at least one sample")
        self._samples = samples
        self._num_samples = len(samples)
        self._history_markers = read_history_markers(payload.get("history_markers", ()), num_samples=len(samples))
        self._schema = _build_training_source_schema(self._sample_context(0), payload.get("fight_scene_context"))
        self._job_tag = str(payload["job_tag"])
        self._fight_id = str(payload["fight_id"])
        project = load_project_config(job_tag=self._job_tag)
        action_space = ActionSpace.from_config(project)
        self._action_keys = action_space.action_keys
        self._state_layout = self.schema.state_layout(self._action_keys)
        self._action_to_vocab_id = action_space.action_to_vocab_id
        self._action_is_gcd = action_space.action_is_gcd
        current_tokens = []
        history = ([], [], [])
        for sample_index in range(self._num_samples):
            context = self._sample_context(sample_index)
            require_version(context.get("schema_version"), CANONICAL_CONTEXT_SCHEMA_VERSION, "canonical context schema")
            validate_state_feature_keys(context["state_history_context"], self._state_layout)
            history = _checked_history(context, history, sample_index)
            if tuple(context.get("action_keys", ())) != self._action_keys:
                raise ValueError("training output action space must match enabled configured actions")
            for key in ("action_legal_mask", "action_values"):
                values = context.get(key)
                if not isinstance(values, list) or len(values) != self.num_actions:
                    raise ValueError(f"{key} must match the fixed output action space")
            if any(not isinstance(value, bool) for value in context["action_legal_mask"]):
                raise ValueError("action_legal_mask must contain booleans")
            values = context["action_values"]
            if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in values):
                raise ValueError("action_values must contain numeric request-time values")
            current = context.get("current_state_context")
            validate_state_feature_keys(current, self._state_layout)
            tokens = current.get("tokens")
            if not isinstance(tokens, (list, tuple)) or len(tokens) != 1:
                raise ValueError("current_state_context must contain exactly one request state token")
            current_tokens.append(tokens[0])
        self._history = history
        self._current_states = state_token_tensors(current_tokens, self._state_layout)
        self._skill_feature_names = derive_skill_feature_names(project.job)
        for marker in self._history_markers:
            self.history_markers(marker["step"] - 1)

    @property
    def schema(self) -> TrainingSchema:
        return self._schema

    @property
    def job_tag(self) -> str:
        return self._job_tag

    @property
    def fight_id(self) -> str:
        return self._fight_id

    @property
    def ranking(self) -> dict[str, object] | None:
        return self._payload.get("ranking")

    @property
    def num_samples(self) -> int:
        return self._num_samples

    @property
    def num_actions(self) -> int:
        return len(self._action_keys)

    @property
    def action_keys(self) -> tuple[str, ...]:
        return self._action_keys

    @property
    def action_to_vocab_id(self) -> tuple[int, ...]:
        return self._action_to_vocab_id

    @property
    def action_is_gcd(self) -> tuple[bool, ...]:
        return self._action_is_gcd

    @property
    def skill_feature_names(self) -> tuple[str, ...]:
        return self._skill_feature_names

    def step_metadata(self, sample_idx: int) -> dict[str, object]:
        sample = self._sample(sample_idx)
        return {
            "fight_id": self.fight_id,
            "job_tag": self.job_tag,
            "step": int(sample.get("step", 0)),
            "source_step": int(sample.get("source_step", sample.get("step", 0))),
            "time_offset": float(sample.get("time_offset", 0.0)),
            "request_time_offset": float(sample.get("request_time_offset", sample.get("time_offset", 0.0))),
        }

    def label(self, sample_idx: int) -> dict[str, object]:
        label = self._sample(sample_idx).get("label", {})
        return dict(label) if isinstance(label, dict) else {}

    def history_length(self, sample_idx: int) -> int:
        return len(self._sample_context(sample_idx)["skill_history_context"])

    def history_rows(self):
        """借用已校验的技能与执行统计，只将最终前缀中的状态向量化一次。"""
        skills, states, metrics = self._history
        return skills, state_token_tensors(states, self._state_layout), metrics

    @property
    def history_marker_bank(self) -> tuple[dict[str, object], ...]:
        """完整离散标记只用于落盘，不混入技能和状态数值历史。"""
        return tuple(dict(marker) for marker in self._history_markers)

    def history_markers(self, sample_idx: int) -> tuple[dict[str, object], ...]:
        """返回当前样本已发生的独立标记，保留同长度历史之间的事件边界。"""
        return visible_history_markers(
            self._history_markers, sample_idx,
            step=self._sample(sample_idx).get("step"), history_length=self.history_length(sample_idx),
        )

    def action_legal_mask_batch(self, start: int, end: int):
        indices = self._sample_range(start, end)
        return torch.tensor(
            [self._sample_context(index)["action_legal_mask"] for index in indices],
            dtype=torch.bool,
        ).reshape(end - start, self.num_actions)

    def action_values_batch(self, start: int, end: int, *, dtype):
        indices = self._sample_range(start, end)
        return torch.tensor(
            [self._sample_context(index)["action_values"] for index in indices], dtype=dtype,
        ).reshape(end - start, self.num_actions)

    def current_state_batch(self, start: int, end: int, *, dtype):
        if dtype != torch.float32:
            raise ValueError("raw state matrices require FP32 before delta encoding")
        self._sample_range(start, end)
        # 只复制当前分片；直接返回整场矩阵的 view 会让 torch.save 把整场底层 storage 重复写入每片。
        return StateTokenTensors(
            self._current_states.base_values[start:end].clone(),
            self._current_states.base_null_mask[start:end].clone(),
            self._current_states.skill_state[start:end].clone(),
        )

    def scene_tokens(self, sample_idx: int, *, float_dtype, int_dtype):
        feature_dim = self.schema.scene_feature_dim()
        if feature_dim == 0:
            return (
                torch.zeros((0, 0), dtype=float_dtype),
                torch.zeros((0,), dtype=int_dtype),
            )

        self._sample(sample_idx)
        vectors = []
        scene_types: list[int] = []
        fight_scene_context = self._payload.get("fight_scene_context", {})
        if not isinstance(fight_scene_context, dict):
            fight_scene_context = {}

        for window_schema in self.schema.scene_windows:
            context_payload = fight_scene_context.get(window_schema.context_key, {})
            if not isinstance(context_payload, dict):
                continue
            raw_tokens = context_payload.get("tokens", [])
            if not isinstance(raw_tokens, list) or not raw_tokens:
                continue
            token_values = torch.tensor(raw_tokens, dtype=float_dtype)
            if token_values.ndim != 2 or token_values.shape[1] != len(window_schema.feature_keys):
                raise ValueError(f"scene token width mismatch: {window_schema.context_key}")
            vectors.append(torch.nn.functional.pad(token_values, (0, feature_dim - token_values.shape[1])))
            scene_types.extend([window_schema.scene_type_id] * len(raw_tokens))

        if not vectors:
            return (
                torch.zeros((0, feature_dim), dtype=float_dtype),
                torch.zeros((0,), dtype=int_dtype),
            )
        return torch.cat(vectors, dim=0), torch.tensor(scene_types, dtype=int_dtype)

    def _sample(self, sample_idx: int) -> dict[str, object]:
        if not 0 <= sample_idx < self._num_samples:
            raise IndexError(f"training sample index out of range: {sample_idx}")
        sample = self._samples[sample_idx]
        if not isinstance(sample, dict):
            raise TypeError(f"training sample {sample_idx} must be a mapping")
        return sample

    def _sample_range(self, start: int, end: int) -> range:
        if not 0 <= start <= end <= self._num_samples:
            raise IndexError(f"training sample range out of bounds: [{start}, {end})")
        return range(start, end)

    def _sample_context(self, sample_idx: int) -> dict[str, object]:
        context = self._sample(sample_idx).get("context")
        if not isinstance(context, dict):
            raise TypeError(f"training sample {sample_idx} context must be a mapping")
        return context


def _checked_history(context, previous, sample_idx):
    """校验只追加的三组历史，末次观测即完整 bank 的原料。"""
    state = context["state_history_context"]
    current = (context.get("skill_history_context"), state.get("tokens"), state.get("execution_metrics"))
    start = len(previous[0])
    if not isinstance(current[0], list):
        raise TypeError("skill_history_context must be a list")
    length = len(current[0])
    if length < start:
        raise ValueError(f"training history length moved backwards: sample={sample_idx}")
    for field, old, rows in zip(("skill", "state", "execution_metrics"), previous, current, strict=True):
        if not isinstance(rows, list) or len(rows) != length:
            raise ValueError(f"training history length mismatch: sample={sample_idx} field={field}")
        # 原生增量复用行引用。正常路径用列表比较，仅在报错时定位首条变动。
        if rows[:start] != old:
            index = next(i for i, row in enumerate(old) if row != rows[i])
            raise ValueError(f"training history prefix changed: sample={sample_idx} row={index} field={field}")
        if not all(isinstance(row, dict) for row in rows[start:]):
            raise TypeError(f"{field} history rows must contain mappings")
    return current


def _build_training_source_schema(first_context, fight_scene_context) -> TrainingSchema:
    context_schema = build_output_context_schema_metadata(first_context)
    history_state_keys = context_schema["state_history_feature_keys"]
    current_state_keys = context_schema["current_state_feature_keys"]
    if history_state_keys != current_state_keys:
        raise ValueError("state history and current state feature keys must match")

    if not isinstance(fight_scene_context, dict):
        fight_scene_context = {}
    scene_windows = []
    for context_key, scene_type_id in SCENE_WINDOW_ORDER:
        context_payload = fight_scene_context.get(context_key, {})
        feature_keys = ()
        if isinstance(context_payload, dict):
            feature_keys = tuple(context_payload.get("feature_keys", ()))
        scene_windows.append(
            SceneWindowSchema.from_feature_keys(
                context_key=context_key,
                feature_keys=feature_keys,
                scene_type_id=scene_type_id,
            )
        )

    return TrainingSchema(
        scene_context_mode=SCENE_CONTEXT_ABSOLUTE_MODE,
        scene_windows=tuple(scene_windows),
        state_groups=tuple(StateFeatureGroup(group.group_key, group.feature_keys_field,
                                            tuple(history_state_keys[group.group_key]), group.encoding)
                           for group in STATE_VECTOR_GROUP_SCHEMAS),
        state_snapshots=STATE_SNAPSHOTS,
        skill_history_fields=SKILL_HISTORY_FIELDS,
    )
