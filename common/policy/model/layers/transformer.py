"""Transformer 层定义、激活重算与运行时诊断。"""

from __future__ import annotations

import math
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..attention.grouped_attention import GroupedQueryAttention
from .activation import (
    activation_hidden,
    gated_hidden_dim,
    resolve_pointwise_activation,
    uses_gate,
)

_compiled_activation_hidden = torch.compile(activation_hidden, fullgraph=True, dynamic=True)


@torch.compile(fullgraph=True, dynamic=True)
def _packed_activation(pointwise, projected, limit):
    # 将拆分留在编译图内，反向可直接生成两路投影共用的连续梯度。
    torch._dynamo.mark_static(projected, -1)
    up, gate = projected.chunk(2, dim=-1)
    return activation_hidden(pointwise, up, gate=gate, limit=limit)


class _SwiGLUDropout(torch.autograd.Function):
    """前向沿用原生 dropout 掩码，反向一次写回合并投影的两路梯度。"""

    @staticmethod
    def forward(ctx, projected, limit, p):
        hidden = _packed_activation(F.silu, projected, limit)
        output, mask = torch.ops.aten.native_dropout.default(hidden, p, True)
        ctx.save_for_backward(projected, mask)
        ctx.limit, ctx.scale = limit, 1.0 / (1.0 - p)
        return output

    @staticmethod
    def backward(ctx, grad):
        from .swiglu_cuda import swiglu_dropout_backward

        projected, mask = ctx.saved_tensors
        return swiglu_dropout_backward(projected, grad, mask, ctx.limit, ctx.scale), None, None


class TraceableTransformerEncoderLayer(nn.TransformerEncoderLayer):
    """使用无参数 RMSNorm 的 Transformer 层，同时提供逐 head attention。"""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu",
        layer_norm_eps: float = 1e-5,
        batch_first: bool = False,
        norm_first: bool = False,
        bias: bool = True,
        device=None,
        dtype=None,
        *,
        num_kv_heads: int | None = None,
        qk_norm_scale: float = 1.2,
        swiglu_limit: float = 10.0,
    ):
        if dim_feedforward < 1:
            raise ValueError("dim_feedforward must be positive")
        if (
            isinstance(qk_norm_scale, bool)
            or not isinstance(qk_norm_scale, (int, float))
            or not math.isfinite(qk_norm_scale)
            or qk_norm_scale <= 0
        ):
            raise ValueError("qk_norm_scale must be a finite positive number")
        self.qk_norm_scale = float(qk_norm_scale)
        self.swiglu_limit = swiglu_limit
        use_swiglu = uses_gate(activation)
        # 三个投影取代两个投影；保持同一 ff_dim 配置下矩阵参数量近似相等。
        hidden_dim = gated_hidden_dim(
            activation,
            in_features=d_model,
            out_features=d_model,
            hidden_dim=dim_feedforward,
        )
        super().__init__(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            activation=(
                resolve_pointwise_activation(activation) if use_swiglu else activation
            ),
            layer_norm_eps=layer_norm_eps,
            batch_first=batch_first,
            norm_first=norm_first,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        # 父类融合路径固定执行 LayerNorm；所有激活都走模块调用，避免绕过 RMSNorm。
        self.activation_relu_or_gelu = 0
        self.norm1 = nn.RMSNorm(
            d_model, eps=layer_norm_eps, elementwise_affine=False,
            device=device, dtype=dtype,
        )
        self.norm2 = nn.RMSNorm(
            d_model, eps=layer_norm_eps, elementwise_affine=False,
            device=device, dtype=dtype,
        )
        if num_kv_heads is None:
            num_kv_heads = int(nhead)
        num_kv_heads = int(num_kv_heads)
        if num_kv_heads <= 0 or num_kv_heads > self.self_attn.num_heads:
            raise ValueError("num_kv_heads must be between 1 and nhead")
        if self.self_attn.num_heads % num_kv_heads != 0:
            raise ValueError("nhead must be divisible by num_kv_heads")
        self.num_kv_heads = num_kv_heads
        if num_kv_heads != self.self_attn.num_heads:
            original_attention = self.self_attn
            self.self_attn = GroupedQueryAttention(
                embed_dim=original_attention.embed_dim,
                num_heads=original_attention.num_heads,
                num_kv_heads=num_kv_heads,
                dropout=original_attention.dropout,
                bias=original_attention.in_proj_bias is not None,
                batch_first=original_attention.batch_first,
                device=original_attention.out_proj.weight.device,
                dtype=original_attention.out_proj.weight.dtype,
            )
        # GELU/ReLU 沿用原有 linear1/linear2 和 state_dict 键，不增加参数。
        self.gate_proj = (
            nn.Linear(d_model, hidden_dim, bias=bias, device=device, dtype=dtype)
            if use_swiglu else None
        )
        self.activation_checkpoint_ffn = False
        self.activation_checkpoint_attention = False
        self.activation_checkpoint_attention_block = False
        self._skip_activation_checkpoint = False
        self._runtime_debug = None
        self._runtime_debug_layer_index: int | None = None

    def set_activation_checkpoint_ffn(self, enabled: bool) -> None:
        """控制训练时是否重算 FFN 中间激活。"""
        self.activation_checkpoint_ffn = bool(enabled)

    def set_activation_checkpoint_attention(self, enabled: bool) -> None:
        """控制训练时是否重算 Attention 中间激活。"""
        self.activation_checkpoint_attention = bool(enabled)

    def set_activation_checkpoint_attention_block(self, enabled: bool) -> None:
        """控制 Attention 重算粒度：整块（含投影）还是只重算 SDPA。"""
        self.activation_checkpoint_attention_block = bool(enabled)

    def set_runtime_debug(self, recorder=None, *, layer_index: int | None = None) -> None:
        """接入可选的层级运行时调试记录器。"""
        self._runtime_debug = recorder
        self._runtime_debug_layer_index = layer_index

    def _debug_stage(self, operation: str):
        if self._runtime_debug is None or self._runtime_debug_layer_index is None:
            return nullcontext()
        return self._runtime_debug.stage(
            f"encoder.layer.{self._runtime_debug_layer_index}.{operation}"
        )

    def _ff_block(self, x: torch.Tensor, *, recompute_gate: bool = False) -> torch.Tensor:
        """执行 FFN；训练 checkpoint 模式下只保存输入并在反向时重算。"""
        if (
            self.activation_checkpoint_ffn
            and not self._skip_activation_checkpoint
            and self.training
            and torch.is_grad_enabled()
        ):
            return checkpoint(self._ff_block_without_checkpoint, x, use_reentrant=False)
        if recompute_gate and self.gate_proj is not None:
            # 只重算两路投影与门控，随机 dropout 始终在重算区外。
            hidden = checkpoint(self._project_gate, x, use_reentrant=False, preserve_rng_state=False)
            return self.dropout2(self.linear2(self.dropout(hidden)))
        return self._ff_block_without_checkpoint(x)

    def _project_gate(self, x, *, dropout=None):
        # 大批量时共享输入转换和矩阵乘，保留独立参数及各自的优化器状态。
        if torch.is_autocast_enabled("cuda") and x.numel() >= 256 * x.shape[-1]:
            up, gate = self.linear1, self.gate_proj
            weight = torch.cat((up.weight, gate.weight))
            bias = torch.cat((up.bias, gate.bias)) if up.bias is not None else None
            projected = F.linear(x, weight, bias)
            if (dropout is not None and dropout.training and 0 < dropout.p < 1
                    and projected.dtype == torch.bfloat16):
                return _SwiGLUDropout.apply(projected, self.swiglu_limit, dropout.p)
            hidden = _packed_activation(self.activation, projected, self.swiglu_limit)
        else:
            hidden = _compiled_activation_hidden(
                self.activation, self.linear1(x), gate=self.gate_proj(x), limit=self.swiglu_limit,
            )
        return dropout(hidden) if dropout is not None else hidden

    def _ff_block_without_checkpoint(self, x: torch.Tensor) -> torch.Tensor:
        """共用 FFN 入口；SwiGLU 为 down(SiLU(gate(x)) * up(x))。"""
        with self._debug_stage("ffn"):
            if self.gate_proj is not None:
                def activate(up, gate):
                    return activation_hidden(
                        self.activation, up, gate=gate, limit=self.swiglu_limit,
                    )

                training = (
                    self.training
                    and torch.is_grad_enabled()
                    and not self._skip_activation_checkpoint
                    and not torch.onnx.is_in_onnx_export()
                )
                if training and x.is_cuda:
                    hidden = self._project_gate(x, dropout=self.dropout)
                else:
                    up, gate = self.linear1(x), self.gate_proj(x)
                    if training and not self.activation_checkpoint_ffn:
                        hidden = checkpoint(activate, up, gate, use_reentrant=False, preserve_rng_state=False)
                    else:
                        hidden = activate(up, gate)
                    hidden = self.dropout(hidden)
                return self.dropout2(self.linear2(hidden))
            return super()._ff_block(x)
