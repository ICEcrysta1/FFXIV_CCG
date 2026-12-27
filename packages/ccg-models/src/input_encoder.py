"""模型输入编码器：把 batch 字段转换成 Transformer token。"""

from __future__ import annotations

from ccg_contracts.context_fields import MODEL_INPUT_FIELDS, tensor_dimensions
from ccg_contracts.data_spec import DataSpec
from ccg_contracts.policy import ModelConfig
from ccg_kernels.normalization.rms import normalize_tokens
from ccg_kernels.packing.sequence import (
    build_position_ids,
    sequence_offsets,
    source_layout,
)
from ccg_kernels.pytorch.backend import nn, torch
from ccg_kernels.pytorch.fields import validate_tensor
from ccg_models.input_contract import TOKEN_ENCODING_CONTRACT

ROLE_SCENE = TOKEN_ENCODING_CONTRACT["role_ids"]["scene"]
ROLE_STATE = TOKEN_ENCODING_CONTRACT["role_ids"]["state"]
ROLE_SKILL = TOKEN_ENCODING_CONTRACT["role_ids"]["skill"]
ROLE_DEAD = TOKEN_ENCODING_CONTRACT["role_ids"]["dead"]


class CausalInputEncoder(nn.Module):
    """将场景、技能和状态独立编码到同一个因果上下文。"""

    def __init__(self, data_spec: DataSpec, config: ModelConfig, vocab_size: int):
        super().__init__()
        if data_spec.scene_dim <= 0:
            raise ValueError("CausalInputEncoder requires a non-empty scene vector")

        d_model = config.d_model
        self.data_spec = data_spec
        self.config = config
        self.skill_embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.skill_feat_proj = nn.Linear(data_spec.skill_feature_dim, d_model)
        self.state_proj = nn.Linear(data_spec.state_dim, d_model)
        self.state_null_proj = nn.Linear(data_spec.base_state_dim, d_model, bias=False)
        self.scene_proj = nn.ModuleList(
            nn.Linear(data_spec.scene_dim, d_model)
            for _ in range(data_spec.num_scene_types)
        )
        self.dead_embed = nn.Embedding(1, d_model)
        self.role_embed = nn.Embedding(4, d_model)
        # 跳过默认随机初始化，让重置标识从零开始且不改变公共参数的随机数序列。
        self.state_reset_proj = nn.utils.skip_init(
            nn.Linear, data_spec.base_state_dim, d_model, bias=False,
            device=self.role_embed.weight.device, dtype=self.role_embed.weight.dtype,
        )
        nn.init.zeros_(self.state_reset_proj.weight)

    def forward(
        self, batch: dict[str, torch.Tensor], *, packed: bool = False, validate_context: bool = False,
    ) -> dict[str, torch.Tensor]:
        if packed and "_packed_count" in batch and "_history_count" in batch and "_death_count" in batch:
            self._validate_batch(batch, validate_context=validate_context)
            with torch.autocast(device_type=batch["history_mask"].device.type, enabled=False):
                return self._packed_input(batch)
        history = self.embed_history(batch, validate_context=validate_context)
        scene_vectors = batch["scene_vectors"].float()
        batch_size, scene_length, _ = scene_vectors.shape
        history_length = batch["history_skill_ids"].shape[1]
        dead_length = batch["history_dead_positions"].shape[1]
        # 输入各块可以独立补齐；进入 Transformer 前按每个样本的有效顺序压紧，
        # 避免不同样本的场景/历史最大宽度相加后超过共享预算。
        history_token_length = 2 * history_length
        prefix_width = min(self.config.context_capacity - 1, scene_length + history_token_length + dead_length)
        device = scene_vectors.device
        d_model = self.config.d_model

        with torch.autocast(device_type=device.type, enabled=False):
            scene_embeds = self._embed_scene(scene_vectors, batch["scene_types"])
        # 请求时冻结的状态位于该次技能之前；技能只能读取此前已知的状态。
        history_tokens = torch.stack((history["state"], history["skill"]), dim=2).reshape(
            batch_size, history_token_length, d_model,
        )
        # 历史与最新状态使用同一个投影，不增加特殊当前状态参数。
        current_state = self._embed_state(
            batch["current_state_vectors"],
            batch["current_state_null_mask"],
            batch["current_state_reset_mask"],
        ).unsqueeze(1)

        source_valid, source_positions = source_layout(
            batch["scene_mask"], batch["history_mask"],
            batch["history_dead_positions"], batch["history_dead_mask"],
        )
        dead_tokens = self.dead_embed.weight[0].float().view(1, 1, d_model).expand(batch_size, dead_length, -1)
        source_tokens = torch.cat((scene_embeds, history_tokens, dead_tokens), dim=1)
        # 无效项不能通过乘零消除：补齐内容即使为 NaN，也不得污染 scatter 的有效结果。
        source_tokens = source_tokens.masked_fill(~source_valid.unsqueeze(-1), 0)
        packed_prefix = source_tokens.new_zeros((batch_size, prefix_width, d_model))
        if prefix_width:
            packed_prefix = packed_prefix.scatter_add(
                1, source_positions.clamp(min=0).unsqueeze(-1).expand(-1, -1, d_model), source_tokens,
            )
        prefix_counts = source_valid.to(torch.long).sum(dim=1)
        prefix_valid = torch.arange(prefix_width, device=device)[None, :] < prefix_counts[:, None]
        content_tokens = torch.cat((packed_prefix, current_state), dim=1)
        position_ids = build_position_ids(prefix_valid=prefix_valid)
        role_ids = _pack_role_ids(
            source_positions, source_valid, prefix_width, batch["scene_mask"], batch["history_mask"], batch["history_dead_mask"],
        )
        with torch.autocast(device_type=device.type, enabled=False):
            tokens = content_tokens + self.role_embed(role_ids).float()
            # 全部角色在 FP32 中合成和统一尺度，不去均值，也不引入仿射参数。
            tokens = normalize_tokens(tokens)

        current_state_position = prefix_width
        current_state_positions = torch.full(
            (batch_size,), current_state_position, dtype=torch.long, device=device,
        )
        current_state_valid = torch.ones(
            (batch_size, 1),
            dtype=torch.bool,
            device=device,
        )
        valid = torch.cat((prefix_valid, current_state_valid), dim=1)
        history_state_positions = source_positions[:, scene_length:scene_length + history_token_length:2]
        history_state_positions = history_state_positions.masked_fill(~batch["history_mask"], 0)
        history_skill_positions = (history_state_positions + 1).masked_fill(~batch["history_mask"], 0)
        encoded = {
            "tokens": tokens,
            "padding_mask": ~valid,
            "prefix_valid": prefix_valid,
            "valid": valid,
            "scene_length": scene_length,
            "prefix_length": prefix_width,
            "position_ids": position_ids,
            "role_ids": role_ids,
            "history_skill_positions": history_skill_positions,
            "history_state_positions": history_state_positions,
            "history_dead_positions": source_positions[:, scene_length + history_token_length:].masked_fill(~batch["history_dead_mask"], 0),
            "current_state_position": current_state_position,
            "current_state_positions": current_state_positions,
        }
        if self.training and tokens.is_cuda and "_packed_count" in batch:
            encoded["_packed_count"] = batch["_packed_count"]
        return encoded

    def _packed_input(self, batch):
        """先筛出有效行再做 FP32 投影，直接构造变长主干的扁平输入。"""
        history, scene, dead = batch["history_mask"], batch["scene_mask"], batch["history_dead_mask"]
        count = batch["_packed_count"]
        history_count, dead_count = batch["_history_count"], batch["_death_count"]
        batch_size, scene_width = scene.shape
        scene_count = count - batch_size - 2 * history_count - dead_count
        valid, positions = source_layout(scene, history, batch["history_dead_positions"], dead)
        lengths = valid.sum(1, dtype=torch.int32) + 1
        cu = sequence_offsets(lengths)
        torch._assert_async(
            (cu[-1] == count) & (history.sum() == history_count) & (dead.sum() == dead_count)
            & (lengths <= self.config.context_capacity).all(),
            "packed token counts do not match input masks or exceed context capacity",
        )
        history_rows = torch.nonzero_static(history.flatten(), size=history_count).flatten()
        scene_rows = torch.nonzero_static(scene.flatten(), size=scene_count).flatten()
        dead_rows = torch.nonzero_static(dead.flatten(), size=dead_count).flatten()

        def select(name, rows):
            return batch[name].flatten(0, 1).index_select(0, rows)

        def state_rows(field):
            return torch.cat((select("history_" + field, history_rows), batch["current_" + field]))

        states = self._embed_state(
            state_rows("state_vectors"), state_rows("state_null_mask"), state_rows("state_reset_mask"),
        )
        # 同类 token 共享角色向量。状态块末尾依次放各样本的当前状态。
        role = self.role_embed.weight
        content = states + role[ROLE_STATE]
        if valid.shape[1]:
            # 整批无前缀时让对应参数的梯度保持为 None，与普通路径的优化器更新一致。
            skills = self._embed_skill(
                select("history_skill_ids", history_rows), select("history_skill_features", history_rows),
            )
            scenes = self._embed_scene(select("scene_vectors", scene_rows), select("scene_types", scene_rows))
            content = torch.cat((
                content, skills + role[ROLE_SKILL], scenes + role[ROLE_SCENE],
                (self.dead_embed.weight[0] + role[ROLE_DEAD]).expand(dead_count, -1),
            ))
        # 只重排一维索引，避免按补齐宽度构造并回传整批特征。
        offsets = positions + cu[:-1, None]
        end = scene_width + 2 * history.shape[1]
        state_pos = offsets[:, scene_width:end:2].flatten().index_select(0, history_rows)
        order = torch.cat((
            state_pos, cu[1:] - 1, state_pos + 1,
            offsets[:, :scene_width].flatten().index_select(0, scene_rows),
            offsets[:, end:].flatten().index_select(0, dead_rows),
        ))
        indices = torch.arange(count, device=history.device)
        inverse = torch.empty_like(order).scatter_(0, order, indices)
        tokens = normalize_tokens(content.index_select(0, inverse))
        starts = cu[:-1].long()
        row_start = torch.zeros_like(indices).scatter_(0, starts, starts).cummax(0).values
        return {
            "tokens": tokens.unsqueeze(0),
            "position_ids": (indices - row_start).unsqueeze(0),
            "cu_seqlens": cu,
            "valid": torch.nn.functional.pad(valid, (0, 1), value=True),
        }

    def _embed_scene(self, vectors, types):
        projected = torch.stack([projection(vectors) for projection in self.scene_proj], dim=-2)
        index = types[..., None, None].expand(*types.shape, 1, self.config.d_model)
        return projected.gather(-2, index).squeeze(-2)

    def _embed_skill(self, ids, features):
        return self.skill_embed(ids).float() + self.skill_feat_proj(features.float())

    def embed_history(
        self, batch: dict[str, torch.Tensor], *, validate_context: bool = False,
    ) -> dict[str, torch.Tensor]:
        """返回历史技能、状态的原始 content；role 和 RMSNorm 由 forward 统一施加。"""
        self._validate_batch(batch, validate_context=validate_context)
        with torch.autocast(device_type=batch["history_skill_features"].device.type, enabled=False):
            return {
                "skill": self._embed_skill(batch["history_skill_ids"], batch["history_skill_features"]),
                "state": self._embed_state(
                    batch["history_state_vectors"],
                    batch["history_state_null_mask"],
                    batch["history_state_reset_mask"],
                ),
            }

    def _embed_state(self, values, null_mask, reset_mask) -> torch.Tensor:
        """已编码数值、缺失及 ABS 重置标识统一在 FP32 中投影和相加。"""
        with torch.autocast(device_type=values.device.type, enabled=False):
            return (
                self.state_proj(values.float())
                + self.state_null_proj(null_mask.float())
                + self.state_reset_proj(reset_mask.float())
            )

    def _validate_batch(self, batch: dict[str, torch.Tensor], *, validate_context: bool) -> None:
        scene = batch.get("scene_vectors")
        history = batch.get("history_skill_ids")
        deaths = batch.get("history_dead_positions")
        scene_shape = scene.shape if isinstance(scene, torch.Tensor) and scene.ndim == 3 else (None, None)
        dimensions = tensor_dimensions(
            self.data_spec, batch=scene_shape[0], scene=scene_shape[1],
            history=history.shape[1] if isinstance(history, torch.Tensor) and history.ndim == 2 else None,
            dead=deaths.shape[1] if isinstance(deaths, torch.Tensor) and deaths.ndim == 2 else None,
        )
        for field in MODEL_INPUT_FIELDS:
            if field.name not in batch:
                raise ValueError(f"missing model input: {field.name}")
            # 数值入口固定为 FP32，禁止在投影之前提前量化。
            validate_tensor(field, batch[field.name], dimensions)
        if validate_context or (batch["scene_mask"].device.type == "cpu" and not torch.compiler.is_compiling()):
            self._validate_context(batch)
        if "action_legal_mask" in batch and batch["action_legal_mask"].shape != (
            batch.get("decision_rows", batch["scene_vectors"]).shape[0], self.data_spec.num_actions,
        ):
            raise ValueError("action legal mask does not match the data spec")

    def _validate_context(self, batch: dict[str, torch.Tensor]) -> None:
        scene_mask, history_mask, dead_mask = batch["scene_mask"], batch["history_mask"], batch["history_dead_mask"]
        scene_types, skill_ids = batch["scene_types"], batch["history_skill_ids"]
        checks = [
            (((scene_types < 0) | (scene_types >= self.data_spec.num_scene_types)).any(), "scene_types out of range"),
            (((skill_ids < 0) | (skill_ids >= self.skill_embed.num_embeddings)).any(), "history_skill_ids out of range"),
        ]
        capacity = self.config.context_capacity
        width = scene_mask.shape[1] + 2 * history_mask.shape[1] + dead_mask.shape[1] + 1
        if dead_mask.shape[1] or width > capacity:
            history_counts = history_mask.sum(dim=1)
        if dead_mask.shape[1]:
            dead_positions = batch["history_dead_positions"]
            invalid = dead_mask & ((dead_positions < 0) | (dead_positions > history_counts[:, None]))
            # 忽略补齐位置，只检查有效标记的稳定顺序。
            previous = dead_positions.masked_fill(~dead_mask, 0).cummax(dim=1).values
            checks.extend((
                (invalid.any(), "history dead positions must reference a visible action boundary"),
                ((dead_mask & (dead_positions < previous)).any(), "history dead positions must be nondecreasing"),
            ))
        if width > capacity:
            token_counts = scene_mask.sum(dim=1) + 2 * history_counts + dead_mask.sum(dim=1) + 1
            checks.append(((token_counts > capacity).any(), f"context token count exceeds model.context_capacity={capacity}"))
        invalid_context = torch.stack([invalid for invalid, _ in checks]).tolist()
        for invalid, (_, message) in zip(invalid_context, checks, strict=True):
            if invalid:
                raise ValueError(message)


def build_role_ids(
    *, scene_mask: torch.Tensor, history_mask: torch.Tensor, prefix_width: int,
    history_dead_positions: torch.Tensor | None = None, history_dead_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """按真实 token 位置生成角色；死亡不改变普通状态/技能的配对。"""
    if history_dead_positions is None:
        history_dead_positions = torch.empty((scene_mask.shape[0], 0), dtype=torch.long, device=scene_mask.device)
    if history_dead_mask is None:
        history_dead_mask = torch.zeros_like(history_dead_positions, dtype=torch.bool)
    valid, positions = source_layout(scene_mask, history_mask, history_dead_positions, history_dead_mask)
    return _pack_role_ids(positions, valid, prefix_width, scene_mask, history_mask, history_dead_mask)


def _pack_role_ids(positions, valid, prefix_width, scene_mask, history_mask, dead_mask):
    action_roles = torch.stack((torch.full_like(history_mask, ROLE_STATE, dtype=torch.long),
                                torch.full_like(history_mask, ROLE_SKILL, dtype=torch.long)), dim=2).flatten(1)
    roles = torch.cat((torch.full_like(scene_mask, ROLE_SCENE, dtype=torch.long),
                       action_roles,
                       torch.full_like(dead_mask, ROLE_DEAD, dtype=torch.long)), dim=1)
    prefix_roles = roles.new_zeros((roles.shape[0], prefix_width))
    if prefix_width:
        prefix_roles = prefix_roles.scatter_add(1, positions, roles.masked_fill(~valid, 0))
    return torch.cat((prefix_roles, roles.new_full((roles.shape[0], 1), ROLE_STATE)), dim=1)
