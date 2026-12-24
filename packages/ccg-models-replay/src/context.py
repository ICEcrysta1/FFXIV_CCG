"""把 live 状态机输出翻译成训练模型 batch。"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass
from functools import cached_property
from threading import Lock

from ccg_config.versions import CANONICAL_CONTEXT_SCHEMA_VERSION, require_version
from ccg_data.encoding.context_encoding import ContextEncoder
from ccg_data.encoding.history_window import (
    history_window_length,
    scene_window_end_times,
)
from ccg_data.encoding.state_features import (
    read_state_tokens,
    validate_state_feature_keys,
)
from ccg_kernels.normalization.state import raw_state_delta
from ccg_kernels.pytorch.backend import torch
from ccg_kernels.pytorch.execution import move_batch
from ccg_runtime.data.numeric import flatten_numeric_mapping
from ccg_runtime.scene.state import SceneFactScheduler, rewrite_scene_player_state

from .scheduler import gcd_request_delay, is_gcd_decision

REPLAY_SKILL_IGNORED_FIELDS = frozenset(
    {"skill_key", "skill_name", "invalid_reason", "skill_id"}
)
_PPS_INPUT_LOCK = Lock()


@dataclass
class SceneTemplateProvider:
    """模型使用完整场景张量，轨迹调度使用同一份数据生成的场景事实。"""

    tokens: tuple[torch.Tensor, torch.Tensor]
    facts: SceneFactScheduler

    @classmethod
    def from_reader(cls, reader, *, initial_sample_index=0, enabled=True):
        if reader.num_samples <= 0:
            raise ValueError("scene cache has no samples")
        if not 0 <= initial_sample_index < reader.num_samples:
            raise ValueError(f"scene sample index {initial_sample_index} out of range: {reader.num_samples} samples")
        if not enabled:
            return cls.empty(reader.schema.scene_feature_dim())
        values, types = reader.scene_tokens(
            initial_sample_index, float_dtype=torch.float32, int_dtype=torch.int32,
        )
        if values.shape[0] == 0:
            raise ValueError("scene cache has no usable scene tokens")
        if values.dtype != torch.float32:
            raise ValueError("raw scene cache must use float32")
        facts = SceneFactScheduler(_scene_context_from_tensors(reader.schema, values, types))
        return cls((values, types), facts)

    @classmethod
    def empty(cls, scene_dim: int):
        if scene_dim <= 0:
            raise ValueError("empty scene requires a positive scene dimension")
        return cls((torch.empty((0, scene_dim), dtype=torch.float32), torch.empty(0, dtype=torch.int32)), SceneFactScheduler(None))


def _scene_context_from_tensors(schema, values, types):
    """只适配保存的列和容器；精度、窗口与边界规则委托共享场景父级。"""
    rows, type_ids = values.tolist(), types.tolist()
    if len(rows) != len(type_ids):
        raise ValueError("raw scene values and types must align")
    windows = {window.scene_type_id: window for window in schema.scene_windows}
    if any(type_id not in windows for type_id in type_ids):
        raise ValueError("raw scene contains an unknown scene type")
    return {
        window.context_key: {
            "feature_keys": list(window.feature_keys),
            "tokens": [row[:len(window.feature_keys)] for row, type_id in zip(rows, type_ids, strict=True)
                       if type_id == window.scene_type_id],
        }
        for window in schema.scene_windows
    }


@dataclass(frozen=True)
class _CachedHistoryFeatureRow:
    """单条不可变历史事件对应的模型特征。"""

    identity: tuple[object, ...]
    skill_token: dict[str, object]
    state_token: dict[str, object]
    skill_id: int
    skill_features: torch.Tensor
    state_vector: torch.Tensor
    state_null_mask: torch.Tensor
    state_skill_state: torch.Tensor
    action_key: str


def observe_live_context(backend, state):
    """按当前决策和下次 GCD 请求时刻读取一次完整上下文。"""
    timestamp = state.timestamp
    return backend.observe_at(
        timestamp, format="vector", next_observation_timestamp=timestamp + gcd_request_delay(state),
    ).context


class LiveBatchBuilder:
    """使用 compiled cache 的 schema 和 scene 模板构造 live 推理输入。

    回放读取完整观测，训练 PPS 用单调游标读取新增历史，
    scene 向量来自 scene provider（模型输入，与状态机解耦）。
    """

    def __init__(
        self,
        *,
        backend,
        vocab,
        normalizer,
        schema,
        skill_feature_names,
        scene_provider,
        device,
        max_history: int | None = None,
        model_config,
        action_keys,
        action_is_gcd,
    ):
        self._backend = backend
        self._vocab = vocab
        self._normalizer = normalizer
        self._schema = schema
        require_version(schema.context_schema_version, CANONICAL_CONTEXT_SCHEMA_VERSION, "saved canonical context schema")
        self._skill_feature_names = tuple(skill_feature_names)
        self._scene_provider = scene_provider
        self._device = device
        self._max_history = max_history
        self._model_config = model_config
        self._action_keys = tuple(action_keys)
        kinds = tuple(action_is_gcd)
        if len(kinds) != len(self._action_keys) or any(type(value) is not bool for value in kinds):
            raise ValueError("saved action kinds must be boolean and align with action vocabulary")
        self._gcd_mask = torch.tensor(kinds, dtype=torch.bool)
        self._ogcd_mask = ~self._gcd_mask
        self._layout = schema.state_layout(self._action_keys)
        self._request_times: list[float] = []
        self._state_dim = self._layout.base_state_dim
        player_group = next(group for group in self._layout.base_groups if group.group_key == "player_state")
        self._history_request_time_index = player_group.feature_keys.index("request_state.time_seconds")
        self._cached_history_rows: list[_CachedHistoryFeatureRow] = []
        self._cached_scene_batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._scene_end_times: tuple[float, ...] = ()
        self._cached_history_device_rows: tuple[_CachedHistoryFeatureRow, ...] | None = None
        self._cached_history_device_tensors: tuple[
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
        ] | None = None
        self._history_cursor: int | None = None

    @property
    def context_metadata(self) -> dict[str, int]:
        """完整历史游标属于宿主审计信息，不进入模型 tensor batch。"""
        if self._history_cursor is None:
            raise RuntimeError("live context metadata requires a successfully built context")
        return {"history_cursor": self._history_cursor}

    def build(self, state, *, max_history: int | None = None):
        canonical = observe_live_context(self._backend, state)
        return self.build_from_canonical(
            canonical,
            gcd_phase=is_gcd_decision(state.context["gcd_remaining_seconds"]),
            max_history=self._max_history if max_history is None else max_history,
            history_markers=self._backend.history_markers,
        )

    @cached_property
    def _context_encoder(self):
        return ContextEncoder(self._normalizer, self._schema, layout=self._layout).to(self._device)

    def build_raw(self, state):
        """PPS 单向推进，工作线程只准备 CPU 原料，合批后统一编码。"""
        canonical = self._backend.observe_vector_delta_at(
            state.timestamp, next_observation_timestamp=state.timestamp + gcd_request_delay(state),
            after_sequence=len(self._request_times),
        ).context
        # Rust 观测并行；CPU 小张量操作频繁释放和重取 GIL，多线程交错会拖慢整批。
        with _PPS_INPUT_LOCK:
            return self._raw_batch(
                canonical, gcd_phase=is_gcd_decision(state.context["gcd_remaining_seconds"]),
                max_history=self._max_history, history_markers=self._backend.history_markers,
                history_start=canonical["history_start"],
            )

    def build_from_canonical(
        self,
        canonical,
        *,
        gcd_phase: bool,
        max_history: int | None = None,
        history_markers=(),
    ):
        """复用决策上下文和调用方阶段；调度计时不从模型特征反推。"""
        batch, keys = self._raw_batch(
            canonical, gcd_phase=gcd_phase, max_history=max_history, history_markers=history_markers,
        )
        return self._context_encoder.encode(move_batch(batch, self._device)), keys

    def _raw_batch(self, canonical, *, gcd_phase, max_history, history_markers, history_start=None):
        require_version(canonical.get("schema_version"), self._schema.context_schema_version, "live canonical context schema")
        canonical = rewrite_scene_player_state(canonical, scene_state_at=self._scene_provider.facts.state_at)
        # 元数据始终校验；历史数值仅解析未命中的不可变行，保留增量缓存收益。
        history_context = canonical["state_history_context"]
        validate_state_feature_keys(history_context, self._layout)
        current_state = read_state_tokens(canonical["current_state_context"], self._layout)
        action_keys = tuple(canonical["action_keys"])
        if not action_keys or len(set(action_keys)) != len(action_keys):
            raise ValueError("live action vocabulary must be nonempty and unique")
        if action_keys != self._action_keys:
            raise ValueError("live action order differs from policy DataSpec")
        current_tokens = canonical["current_state_context"]["tokens"]
        if len(current_tokens) != 1:
            raise ValueError("live context must contain exactly one current state")
        cursor = canonical.get("history_cursor")
        if isinstance(cursor, bool) or not isinstance(cursor, int) or cursor < 0:
            raise ValueError("live canonical context requires a nonnegative history_cursor")
        # 动态场景会改变每块历史的容量；正式回放保留完整记录以重建相同的重置边界。
        states = history_context["tokens"]
        skills = canonical["skill_history_context"]
        if history_start is None:
            self._request_times.clear()
            if len(states) != cursor:
                raise ValueError("complete canonical history is required for shared context planning")
        elif history_start != len(self._request_times) or history_start + len(states) != cursor:
            raise ValueError("live history delta does not match the requested cursor")
        scene_abs_values, scene_types, scene_mask = self._scene_batch_tensors()
        identities = [self._history_row_identity(skill, state) for skill, state in zip(skills, states, strict=True)]
        request_times = torch.tensor([key[2] for key in identities], dtype=torch.float32).tolist()
        if history_start is not None:
            self._request_times.extend(request_times)
            request_times = self._request_times
        visible_length = history_window_length(
            cursor, self._model_config.context_capacity, self._model_config.history_reset_keep,
            request_times=request_times, scene_end_times=self._scene_end_times,
            current_request_time=float(current_state.base_values[0, self._layout.request_time_index]),
            max_history=max_history,
            history_markers=history_markers,
        )
        window_start = cursor - visible_length
        dead_positions = [
            marker["after_history_length"] - window_start for marker in history_markers
            if window_start <= marker["after_history_length"] <= cursor
        ]
        if history_start is None:
            skills = _tail_history(skills, visible_length)
            states = _tail_history(states, visible_length)
            identities = _tail_history(identities, visible_length)
            rows, overlap = self._find_history_overlap(skills, states, identities)
        else:
            rows, overlap = self._cached_history_rows if history_start else [], 0
        for index in range(overlap, len(skills)):
            rows.append(self._build_cached_history_row(
                skills[index], states[index], identities[index], state_context=history_context,
            ))
        # 保留可能重新进入窗口的行；完整的 FP32 请求时间负责重建所有分块边界。
        self._cached_history_rows = rows[-(self._model_config.context_capacity // 2):]
        rows = _tail_history(rows, visible_length)
        (
            history_skill_ids,
            history_skill_features,
            history_state_vectors,
            history_state_null_mask,
            history_state_skill_state,
        ) = self._history_tensors_for_rows(rows)
        history_action_keys = [row.action_key for row in rows]
        current_state_vectors, current_state_null_mask = current_state.base_values, current_state.base_null_mask
        current_state_vectors = current_state_vectors.to(self._device)
        current_state_null_mask = current_state_null_mask.to(self._device)
        previous_values = torch.cat((torch.zeros_like(history_state_vectors[:1]), history_state_vectors[:-1]), dim=0)
        previous_nulls = torch.cat((torch.ones_like(history_state_null_mask[:1]), history_state_null_mask[:-1]), dim=0)
        state_deltas, state_resets = raw_state_delta(
            history_state_vectors, history_state_null_mask, previous_values, previous_nulls,
        )
        current_deltas, current_resets = raw_state_delta(
            current_state_vectors,
            current_state_null_mask,
            history_state_vectors[-1:] if visible_length else None,
            history_state_null_mask[-1:] if visible_length else None,
        )
        action_legal_mask = torch.tensor(canonical["action_legal_mask"], dtype=torch.bool)
        if action_legal_mask.shape != (len(action_keys),):
            raise ValueError("live action legality width differs from action vocabulary")
        action_legal_mask &= self._gcd_mask if gcd_phase else self._ogcd_mask

        history_length = len(history_action_keys)
        batch = {
            "scene_abs_values": scene_abs_values,
            "scene_types": scene_types,
            "scene_mask": scene_mask,
            "history_skill_ids": history_skill_ids.unsqueeze(0),
            "history_skill_features": history_skill_features.unsqueeze(0),
            "history_state_abs_values": history_state_vectors.unsqueeze(0),
            "history_state_delta_values": state_deltas.unsqueeze(0),
            "history_state_null_mask": history_state_null_mask.unsqueeze(0),
            "history_state_delta_reset_mask": state_resets.unsqueeze(0),
            "history_state_skill_state": history_state_skill_state.unsqueeze(0),
            "history_mask": torch.ones(
                (1, history_length),
                dtype=torch.bool,
                device=self._device,
            ),
            "history_dead_positions": torch.tensor([dead_positions], dtype=torch.long, device=self._device),
            "history_dead_mask": torch.ones((1, len(dead_positions)), dtype=torch.bool, device=self._device),
            "current_state_abs_values": current_state_vectors,
            "current_state_delta_values": current_deltas,
            "current_state_null_mask": current_state_null_mask,
            "current_state_delta_reset_mask": current_resets,
            "current_state_skill_state": current_state.skill_state,
            "action_legal_mask": action_legal_mask.unsqueeze(0),
            "history_action_keys": [history_action_keys],
            "action_keys": [list(action_keys)],
        }
        self._history_cursor = cursor
        return batch, list(action_keys)

    def _scene_batch_tensors(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """每个验证副本只把固定 scene 张量搬到目标设备一次。"""
        if self._cached_scene_batch is None:
            scene_abs_values, scene_types = self._scene_provider.tokens
            self._scene_end_times = scene_window_end_times(scene_abs_values, scene_types, self._schema)
            scene_abs_values = scene_abs_values.unsqueeze(0).to(self._device)
            scene_types = scene_types.unsqueeze(0).to(self._device)
            scene_mask = torch.ones(
                (1, scene_abs_values.shape[1]),
                dtype=torch.bool,
                device=self._device,
            )
            self._cached_scene_batch = (scene_abs_values, scene_types, scene_mask)
        return self._cached_scene_batch

    def _history_tensors_for_rows(
        self,
        rows: list[_CachedHistoryFeatureRow],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """复用设备端历史窗口；只传新行，并正确处理窗口滑动或重建。"""
        current_rows = tuple(rows)
        previous_rows = self._cached_history_device_rows
        previous_tensors = self._cached_history_device_tensors

        if previous_rows is None or previous_tensors is None:
            tensors = self._tensorize_history_rows(current_rows)
        elif self._same_history_rows(current_rows, previous_rows):
            tensors = previous_tensors
        elif len(current_rows) < len(previous_rows) and self._same_history_rows(
            current_rows,
            previous_rows[: len(current_rows)],
        ):
            tensors = tuple(tensor[: len(current_rows)] for tensor in previous_tensors)
        elif len(current_rows) > len(previous_rows) and self._same_history_rows(
            previous_rows,
            current_rows[: len(previous_rows)],
        ):
            new_tensors = self._tensorize_history_rows(current_rows[len(previous_rows) :])
            tensors = self._append_history_tensors(previous_tensors, new_tensors)
        else:
            overlap = 0
            for candidate_overlap in range(min(len(previous_rows), len(current_rows)), 0, -1):
                if self._same_history_rows(
                    previous_rows[-candidate_overlap:],
                    current_rows[:candidate_overlap],
                ):
                    overlap = candidate_overlap
                    break
            if overlap == 0:
                tensors = self._tensorize_history_rows(current_rows)
            else:
                dropped_rows = len(previous_rows) - overlap
                base_tensors = tuple(
                    tensor[dropped_rows:] for tensor in previous_tensors
                )
                new_rows = current_rows[overlap:]
                if new_rows:
                    new_tensors = self._tensorize_history_rows(new_rows)
                    tensors = self._append_history_tensors(base_tensors, new_tensors)
                else:
                    tensors = base_tensors

        self._cached_history_device_rows = current_rows
        self._cached_history_device_tensors = tensors
        return tensors

    @staticmethod
    def _same_history_rows(left, right) -> bool:
        return len(left) == len(right) and all(
            left_row is right_row for left_row, right_row in zip(left, right)
        )

    def _tensorize_history_rows(
        self,
        rows: tuple[_CachedHistoryFeatureRow, ...],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not rows:
            return (
                torch.empty((0,), dtype=torch.int32, device=self._device),
                torch.empty(
                    (0, len(self._skill_feature_names)),
                    dtype=torch.float32,
                    device=self._device,
                ),
                torch.empty((0, self._state_dim), dtype=torch.float32, device=self._device),
                torch.empty((0, self._state_dim), dtype=torch.bool, device=self._device),
                torch.empty((0, self._layout.skill_state_dim), dtype=torch.float32, device=self._device),
            )
        return (
            torch.tensor(
                [row.skill_id for row in rows],
                dtype=torch.int32,
                device=self._device,
            ),
            torch.stack([row.skill_features for row in rows]).to(self._device),
            torch.stack([row.state_vector for row in rows]).to(self._device),
            torch.stack([row.state_null_mask for row in rows]).to(self._device),
            torch.stack([row.state_skill_state for row in rows]).to(self._device),
        )

    @staticmethod
    def _append_history_tensors(base_tensors, new_tensors):
        return tuple(
            torch.cat((base, new), dim=0)
            for base, new in zip(base_tensors, new_tensors)
        )

    def _history_row_identity(self, skill_token, state_token) -> tuple[object, ...]:
        """按技能身份和冻结请求时间定位；同刻重复行仍校验完整技能、状态。"""
        player_state = state_token.get("player_state")
        if not isinstance(player_state, (list, tuple)) or len(player_state) <= self._history_request_time_index:
            raise ValueError("live history state lacks request_state.time_seconds")
        request_time = player_state[self._history_request_time_index]
        if isinstance(request_time, bool) or not isinstance(request_time, (int, float)) or not math.isfinite(request_time):
            raise ValueError("live history request_state.time_seconds must be finite numeric")
        return (
            skill_token.get("skill_key"),
            skill_token.get("skill_id"),
            float(request_time),
        )

    def _find_history_overlap(
        self,
        skill_tokens,
        state_tokens,
        identities: list[tuple[object, ...]],
    ) -> tuple[list[_CachedHistoryFeatureRow], int]:
        """识别追加或滑动窗口的重合区，并拒绝复用已变化的历史行。"""
        prefix_length = 0
        for index, row in enumerate(self._cached_history_rows):
            if index >= len(skill_tokens):
                break
            if (
                row.identity != identities[index]
                or row.skill_token != skill_tokens[index]
                or row.state_token != state_tokens[index]
            ):
                break
            prefix_length += 1
        if prefix_length:
            return self._cached_history_rows[:prefix_length], prefix_length

        max_overlap = min(len(self._cached_history_rows), len(skill_tokens))
        for overlap in range(max_overlap, 0, -1):
            cached_rows = self._cached_history_rows[-overlap:]
            if any(
                row.identity != identities[index]
                or row.skill_token != skill_tokens[index]
                or row.state_token != state_tokens[index]
                for index, row in enumerate(cached_rows)
            ):
                continue
            return cached_rows, overlap
        return [], 0

    def _build_cached_history_row(
        self,
        skill_token,
        state_token,
        identity: tuple[object, ...],
        *,
        state_context,
    ) -> _CachedHistoryFeatureRow:
        """把一条历史 token 转成可跨决策复用的 CPU 特征行。"""
        skill_features = self._build_skill_features([skill_token])[0]
        parsed = read_state_tokens({**state_context, "tokens": [state_token]}, self._layout)
        return _CachedHistoryFeatureRow(
            identity=identity,
            skill_token=deepcopy(skill_token),
            state_token=deepcopy(state_token),
            skill_id=self._map_skill_id(skill_token.get("skill_id")),
            skill_features=skill_features.detach().cpu(),
            state_vector=parsed.base_values[0],
            state_null_mask=parsed.base_null_mask[0],
            state_skill_state=parsed.skill_state[0],
            action_key=str(skill_token.get("skill_key", "")),
        )

    def _map_skill_id(self, raw_skill_id) -> int:
        return self._vocab.require_lookup(raw_skill_id, context="live replay")

    def _build_skill_features(self, tokens) -> torch.Tensor:
        feature_rows = []
        for token in tokens:
            if "time_seconds" in token:
                raise ValueError("live skill token must not include time_seconds; rebuild old input artifacts")
            flattened = flatten_numeric_mapping(
                token,
                ignored_keys=REPLAY_SKILL_IGNORED_FIELDS,
            )
            feature_rows.append(
                [
                    float(flattened.get(feature_name, 0.0))
                    for feature_name in self._skill_feature_names
                ]
            )
        if feature_rows:
            values = torch.tensor(feature_rows, dtype=torch.float32)
        else:
            values = torch.zeros(
                (0, len(self._skill_feature_names)),
                dtype=torch.float32,
            )
        return self._normalizer.normalize_skill_features(values, self._skill_feature_names)


def _tail_history(values, length: int):
    """取已规划长度的历史后缀；0 明确表示不提供历史。"""
    if length == 0:
        return []
    return values[-length:]
