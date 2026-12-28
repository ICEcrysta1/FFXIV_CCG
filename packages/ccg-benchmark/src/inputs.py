"""把基准场景和增量引擎观测转换为 checkpoint 的模型张量。"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from ccg_config.versions import CANONICAL_CONTEXT_SCHEMA_VERSION, require_version
from ccg_contracts.context_fields import (
    CURRENT_STATE_RAW_FIELDS,
    HISTORY_RAW_FIELDS,
    MODEL_INPUT_FIELDS,
    RAW_SCENE_FIELDS,
)
from ccg_contracts.output import (
    ACTION_KEYS_KEY,
    ACTION_LEGAL_MASK_KEY,
    CURRENT_STATE_CONTEXT_KEY,
    SKILL_HISTORY_CONTEXT_KEY,
    STATE_HISTORY_CONTEXT_KEY,
)
from ccg_contracts.schema import TrainingSchema
from ccg_data.encoding.context_encoding import ContextEncoder
from ccg_data.encoding.history_window import (
    history_dead_positions,
    history_window_length,
    scene_window_end_times,
)
from ccg_data.encoding.state_features import (
    state_token_tensors,
    validate_state_feature_keys,
)
from ccg_kernels.normalization.state import raw_history_delta, raw_state_delta
from ccg_kernels.pytorch.backend import F, torch
from ccg_runtime.data.numeric import skill_feature_row
from ccg_runtime.scene.state import SceneFactScheduler, rewrite_scene_player_state

if TYPE_CHECKING:
    from ccg_models_inference.policy import PolicyInference


_BENCHMARK_RAW_FIELDS = (
    *CURRENT_STATE_RAW_FIELDS,
    *HISTORY_RAW_FIELDS,
    *RAW_SCENE_FIELDS,
    *(field for field in MODEL_INPUT_FIELDS if field.name in {
        "scene_mask", "history_mask", "history_dead_positions", "history_dead_mask",
    }),
)


class BenchmarkBatchEncoder:
    """共用模型输入契约，每批只进行一次 CPU 上下文编码。"""

    def __init__(self, policy: PolicyInference):
        contract = policy.input_contract
        self.schema = contract.schema
        require_version(
            self.schema.context_schema_version, CANONICAL_CONTEXT_SCHEMA_VERSION, "saved canonical context schema",
        )
        self.spec = policy.data_spec
        self.config = policy.model_config
        self.layout = self.schema.state_layout(self.spec.action_keys)
        self.vocab = contract.create_skill_vocab()
        self.normalizer = contract.create_normalizer()
        with torch.device("cpu"):
            self.context_encoder = ContextEncoder(self.normalizer, self.schema, layout=self.layout)
        normalizer, names = self.normalizer, self.spec.skill_feature_names

        @lru_cache(maxsize=128)
        def normalize_skill_row(row: tuple[float, ...]) -> torch.Tensor:
            features = torch.tensor(row, dtype=torch.float32, device="cpu")
            return normalizer.normalize_skill_features(features, names)

        self._normalize_skill_row = normalize_skill_row

    def new_scene(self, scene: SceneFactScheduler) -> _SceneInputs:
        return _SceneInputs(self, scene)

    def legal_actions(self, canonical: dict[str, object]) -> list[bool]:
        require_version(canonical.get("schema_version"), CANONICAL_CONTEXT_SCHEMA_VERSION, "live canonical context schema")
        if tuple(canonical[ACTION_KEYS_KEY]) != self.spec.action_keys:
            raise ValueError("live action order differs from checkpoint action order")
        legal = canonical[ACTION_LEGAL_MASK_KEY]
        if not isinstance(legal, list) or len(legal) != self.spec.num_actions:
            raise ValueError("live action legality width differs from checkpoint action order")
        return legal

    def encode(self, rows: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        return self.context_encoder.encode(self.collate(rows))

    @staticmethod
    def collate(rows: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        """沿各字段的时间轴补齐场景和历史，保持绝对值为 FP32。"""
        if len(rows) == 1:
            return rows[0]
        batch = {}
        for field in _BENCHMARK_RAW_FIELDS:
            values = [row[field.name] for row in rows]
            if field.sequence_axis is None:
                batch[field.name] = torch.cat(values, dim=0)
            else:
                batch[field.name] = torch.nn.utils.rnn.pad_sequence(
                    [value[0] for value in values], batch_first=True, padding_value=field.padding_value,
                )
        return batch


class _SceneInputs:
    """单场的增量历史和场景窗口。"""

    def __init__(self, encoder: BenchmarkBatchEncoder, scene: SceneFactScheduler):
        self._encoder = encoder
        self._scene = scene
        self._history_request_times: list[float] = []

        with torch.device("cpu"):
            self._history = {
                "history_state_abs_values": torch.empty((0, encoder.layout.base_state_dim), dtype=torch.float32),
                "history_state_null_mask": torch.empty((0, encoder.layout.base_state_dim), dtype=torch.bool),
                "history_state_delta_values": torch.empty((0, encoder.layout.base_state_dim), dtype=torch.float32),
                "history_state_delta_reset_mask": torch.empty((0, encoder.layout.base_state_dim), dtype=torch.bool),
                "history_state_skill_state": torch.empty((0, encoder.layout.skill_state_dim), dtype=torch.float32),
                "history_skill_ids": torch.empty(0, dtype=torch.long),
                "history_skill_features": torch.empty((0, encoder.spec.skill_feature_dim), dtype=torch.float32),
            }
            self._history_mask = torch.empty((1, 0), dtype=torch.bool)
            self._no_deaths = torch.empty((1, 0), dtype=torch.long)
            self._no_deaths_mask = torch.empty((1, 0), dtype=torch.bool)
            values, types = _scene_tensors(encoder.schema, scene.scene_context or {})
            self._scene_batch = {
                "scene_abs_values": values.unsqueeze(0),
                "scene_types": types.unsqueeze(0),
                "scene_mask": torch.ones((1, len(types)), dtype=torch.bool),
            }
            self._scene_end_times = scene_window_end_times(values, types, encoder.schema)

    @property
    def history_cursor(self) -> int:
        return len(self._history_request_times)

    def build(self, canonical: dict[str, object]) -> dict[str, torch.Tensor]:
        """返回合批所需的 CPU 张量。"""
        encoder = self._encoder
        layout = encoder.layout
        history_context = canonical[STATE_HISTORY_CONTEXT_KEY]
        current_context = canonical[CURRENT_STATE_CONTEXT_KEY]
        validate_state_feature_keys(history_context, layout)
        validate_state_feature_keys(current_context, layout)
        skills = canonical[SKILL_HISTORY_CONTEXT_KEY]
        start, cursor = canonical.get("history_start"), canonical.get("history_cursor")
        if type(start) is not int or type(cursor) is not int or start != self.history_cursor or cursor < start:
            raise ValueError("benchmark history delta must start at the current cursor")
        if len(history_context["tokens"]) != cursor - start or len(skills) != cursor - start:
            raise ValueError("benchmark history delta length differs from the cursor range")
        if len(current_context["tokens"]) != 1:
            raise ValueError("live context must contain exactly one current state")

        rewritten = rewrite_scene_player_state(canonical, scene_state_at=self._scene.state_at)
        tokens = rewritten[CURRENT_STATE_CONTEXT_KEY]["tokens"] + rewritten[STATE_HISTORY_CONTEXT_KEY]["tokens"]
        states = state_token_tensors(tokens, layout, device="cpu")
        current_base = states.base_values[:1]
        current_null = states.base_null_mask[:1]
        request_times = self._history_request_times
        time_column = layout.request_time_index
        if cursor > start:
            base, null = states.base_values[1:], states.base_null_mask[1:]
            names = encoder.spec.skill_feature_names
            skill_ids = [encoder.vocab.require_lookup(token.get("skill_id"), context="benchmark history") for token in skills]
            features = torch.stack([encoder._normalize_skill_row(skill_feature_row(token, names)) for token in skills])
            self._reserve_history(cursor)
            history = self._history
            if start:
                previous_values = history["history_state_abs_values"][start - 1:start]
                previous_nulls = history["history_state_null_mask"][start - 1:start]
                if cursor > start + 1:
                    previous_values = torch.cat((previous_values, base[:-1]))
                    previous_nulls = torch.cat((previous_nulls, null[:-1]))
                delta, reset = raw_state_delta(base, null, previous_values, previous_nulls)
            else:
                delta, reset = raw_history_delta(base, null)
            added = {
                "history_state_abs_values": base,
                "history_state_null_mask": null,
                "history_state_delta_values": delta,
                "history_state_delta_reset_mask": reset,
                "history_state_skill_state": states.skill_state[1:],
                "history_skill_ids": torch.tensor(skill_ids, dtype=torch.long, device="cpu"),
                "history_skill_features": features,
            }
            for key, values in added.items():
                history[key][start:cursor].copy_(values)
            request_times = request_times + base[:, time_column].tolist()

        markers = canonical.get("history_markers", ())
        length = history_window_length(
            cursor, encoder.config.context_capacity, encoder.config.history_reset_keep,
            request_times=request_times, scene_end_times=self._scene_end_times,
            current_request_time=float(current_base[0, time_column]), history_markers=markers,
        )
        start = cursor - length
        window = {key: values[start:cursor] for key, values in self._history.items()}
        history_base = window["history_state_abs_values"]
        history_null = window["history_state_null_mask"]
        if start and length:
            # 裁剪只改变首行的前驱，其他行继续复用写入时的差分。
            first_delta, first_reset = raw_state_delta(history_base[:1], history_null[:1])
            for key, first in (("history_state_delta_values", first_delta), ("history_state_delta_reset_mask", first_reset)):
                window[key] = torch.cat((first, window[key][1:]))
        current_delta, current_reset = raw_state_delta(
            current_base, current_null,
            history_base[-1:] if length else None,
            history_null[-1:] if length else None,
        )
        # 原生增量仅截取动作历史，死亡标记仍对完整历史编号。
        deaths = history_dead_positions(markers, cursor, length)

        raw_batch = {
            **self._scene_batch,
            **{key: values.unsqueeze(0) for key, values in window.items()},
            "history_mask": self._history_mask[:, :length],
            "history_dead_positions": torch.tensor([deaths], dtype=torch.long, device="cpu") if deaths else self._no_deaths,
            "history_dead_mask": torch.ones((1, len(deaths)), dtype=torch.bool, device="cpu") if deaths else self._no_deaths_mask,
            "current_state_abs_values": current_base,
            "current_state_delta_values": current_delta,
            "current_state_null_mask": current_null,
            "current_state_delta_reset_mask": current_reset,
            "current_state_skill_state": states.skill_state[:1],
        }
        self._history_request_times = request_times
        return raw_batch

    def _reserve_history(self, length: int) -> None:
        capacity = self._history_mask.shape[1]
        if length <= capacity:
            return
        capacity = max(length, capacity * 2, 16)
        for key, values in self._history.items():
            expanded = values.new_empty((capacity, *values.shape[1:]))
            expanded[:self.history_cursor].copy_(values[:self.history_cursor])
            self._history[key] = expanded
        self._history_mask = torch.ones((1, capacity), dtype=torch.bool, device="cpu")


def _scene_tensors(schema: TrainingSchema, scene_context: dict[str, object]) -> tuple[torch.Tensor, torch.Tensor]:
    """用 checkpoint 的场景列和类型 ID 装配原始窗口。"""
    dimension = schema.scene_feature_dim()
    values, types = [], []
    for window in schema.scene_windows:
        payload = scene_context.get(window.context_key)
        if payload is None:
            continue
        if tuple(payload["feature_keys"]) != window.feature_keys:
            raise ValueError(f"scene feature keys differ from checkpoint: {window.context_key}")
        tokens = payload["tokens"]
        if not tokens:
            continue
        rows = torch.tensor(tokens, dtype=torch.float32)
        if rows.ndim != 2 or rows.shape[1] != window.feature_dim:
            raise ValueError(f"scene token width differs from checkpoint: {window.context_key}")
        if not bool(torch.isfinite(rows).all()):
            raise ValueError(f"scene tokens must remain finite in FP32: {window.context_key}")
        values.append(F.pad(rows, (0, dimension - window.feature_dim)))
        types.extend([window.scene_type_id] * len(tokens))
    return (
        torch.cat(values) if values else torch.empty((0, dimension), dtype=torch.float32),
        torch.tensor(types, dtype=torch.long),
    )
