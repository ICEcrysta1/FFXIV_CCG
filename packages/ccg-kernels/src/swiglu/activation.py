"""SwiGLU 的 FP32 裁剪、合并投影与训练反向。"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F


def activation_hidden(
    pointwise: Callable[[torch.Tensor], torch.Tensor],
    up: torch.Tensor,
    *,
    gate: torch.Tensor,
    limit: float = 10.0,
) -> torch.Tensor:
    # 与低精度专家的数值边界一致：门控只截上界，up 对称截断，乘积保持 FP32。
    dtype = up.dtype
    with torch.autocast(device_type=up.device.type, enabled=False):
        gate = gate.float().clamp(max=limit)
        up = up.float().clamp(min=-limit, max=limit)
        hidden = pointwise(gate) * up
    return hidden.to(dtype)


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


def project_gate(x, up, gate, activation, limit, *, dropout=None):
    # 大批量时共享输入转换和矩阵乘，保留独立参数及各自的优化器状态。
    if torch.is_autocast_enabled("cuda") and x.numel() >= 256 * x.shape[-1]:
        weight = torch.cat((up.weight, gate.weight))
        bias = torch.cat((up.bias, gate.bias)) if up.bias is not None else None
        projected = F.linear(x, weight, bias)
        if (dropout is not None and dropout.training and 0 < dropout.p < 1
                and projected.dtype == torch.bfloat16):
            return _SwiGLUDropout.apply(projected, limit, dropout.p)
        hidden = _packed_activation(activation, projected, limit)
    else:
        hidden = _compiled_activation_hidden(
            activation, up(x), gate=gate(x), limit=limit,
        )
    return dropout(hidden) if dropout is not None else hidden
