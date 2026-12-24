"""BC 训练用的串行多步预测与逐深度交叉熵。"""

from __future__ import annotations

import torch
from ccg_contracts.policy import ModelConfig
from torch import nn
from torch.nn import functional as F

from ..attention.attention_masks import SegmentAttentionMask
from ..causal.encoder import AttentionPrefix, run_causal_layer
from ..normalization.rms import normalize_tokens
from ..preln.transformer import TraceableTransformerEncoderLayer
from ..rope.position_encoding import RotaryPositionEncoding


class _PredictionStage(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.projection = nn.Linear(2 * config.d_model, config.d_model, bias=False)
        self.block = TraceableTransformerEncoderLayer.from_config(config)

    def forward(self, previous, teacher, positions, rotary, prefix, mask):
        fused = self.projection(torch.cat((previous, teacher), dim=-1))
        hidden, *_ = run_causal_layer(
            self.block,
            fused,
            key_valid=None,
            position_ids=positions,
            rotary_position_encoding=rotary,
            existing_key=prefix.key,
            existing_value=prefix.value,
            existing_length=prefix.key.shape[2],
            segment_mask=mask,
        )
        return normalize_tokens(hidden)


class MultiTokenPrediction(nn.Module):
    """第 k 级读取上一级表示和真实前一动作，输出供共享动作头使用的表示。"""

    def __init__(self, config: ModelConfig, depth: int):
        super().__init__()
        if depth < 1:
            raise ValueError("MTP depth must be positive")
        self.stages = nn.ModuleList(_PredictionStage(config) for _ in range(depth))
        for parameter in self.parameters():
            if parameter.ndim > 1:
                nn.init.xavier_uniform_(parameter)

    def forward(
        self,
        current_hidden: torch.Tensor,
        teacher_embeddings: torch.Tensor,
        prefix: AttentionPrefix,
        rotary: RotaryPositionEncoding,
        *,
        rows: torch.Tensor | None = None,
        columns: torch.Tensor | None = None,
        offsets: torch.Tensor | None = None,
        width: int = 1,
    ) -> torch.Tensor:
        """同一窗口内的决策共享主干 K/V，各级只读自己的前缀和融合动作。"""
        positions = prefix.valid.sum(1, keepdim=True)
        if rows is None:
            allowed = F.pad(prefix.valid, (0, 1), value=True)[:, None, None, :]
            previous = current_hidden[:, None]
            teachers = teacher_embeddings[:, None]
        else:
            # K/V 在普通批次的末位前可能有 padding，按有效位置编号截断。
            shape = (prefix.valid.shape[0], width)
            positions = positions.expand(shape).clone()
            positions[rows, columns] -= offsets
            visible = prefix.valid[:, None, :] & (prefix.valid.cumsum(1)[:, None, :] <= positions[:, :, None])
            own = torch.eye(width, dtype=torch.bool, device=rows.device).expand(shape[0], -1, -1)
            allowed = torch.cat((visible, own), dim=-1)[:, None]
            previous = current_hidden.new_zeros(*shape, current_hidden.shape[-1])
            teachers = teacher_embeddings.new_zeros(*shape, *teacher_embeddings.shape[1:])
            previous[rows, columns] = current_hidden
            teachers[rows, columns] = teacher_embeddings
        mask = SegmentAttentionMask(allowed, allowed, None, False)
        previous = normalize_tokens(previous)
        outputs = []
        for stage, teacher in zip(self.stages, normalize_tokens(teachers).unbind(dim=2), strict=True):
            previous = stage(previous, teacher, positions, rotary, prefix, mask)
            outputs.append(previous)
            # 历史按状态、动作交替编号。跳过未来状态的位置，不引入它的值。
            positions = positions + 2
        future = torch.stack(outputs, dim=2)
        return future[:, 0] if rows is None else future[rows, columns]


def mtp_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """各级 CE 按有效标签数归一化，权重逐级减半且总和为 1，空列贡献为零。"""
    losses = F.cross_entropy(
        logits.float().flatten(0, 1), targets.flatten(), reduction="none", ignore_index=-100,
    ).view_as(targets)
    counts = targets.ne(-100).sum(dim=0).clamp_min(1)
    weights = torch.exp2(-torch.arange(targets.shape[1], device=targets.device, dtype=torch.float32))
    return (losses.sum(dim=0) / counts * weights).sum() / weights.sum()
