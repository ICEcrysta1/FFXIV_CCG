"""CUDA 训练专用的 SwiGLU 与 dropout 融合反向核。"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _swiglu_backward(x, dy, mask, dx, count, limit, scale, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = pos < count
    # 合并投影的每一行按 up、gate 顺序连续存储。
    idx = pos + (pos // WIDTH) * WIDTH
    up = tl.load(x + idx, valid, 0.).to(tl.float32)
    gate = tl.load(x + idx + WIDTH, valid, 0.).to(tl.float32)
    grad = tl.load(dy + pos, valid, 0.).to(tl.float32)
    keep = tl.load(mask + pos, valid, False)
    # 保留原生 dropout 反向写回 BF16 的舍入，裁剪边界处梯度仍可通过。
    grad = (grad * keep * scale).to(tl.bfloat16).to(tl.float32)
    u = tl.minimum(tl.maximum(up, -limit, tl.PropagateNan.ALL), limit, tl.PropagateNan.ALL)
    g = tl.minimum(gate, limit, tl.PropagateNan.ALL)
    denom = libdevice.exp(-g) + 1.
    sigmoid = 1. / denom
    du = tl.where((up >= -limit) & (up <= limit), grad * (g / denom), 0.)
    dg = tl.where(gate <= limit, (grad * u * sigmoid) * (1. + g * (1. - sigmoid)), 0.)
    tl.store(dx + idx, du, valid)
    tl.store(dx + idx + WIDTH, dg, valid)


def swiglu_dropout_backward(projected, grad, mask, limit, scale):
    result = torch.empty_like(projected)
    _swiglu_backward[(triton.cdiv(grad.numel(), 1024),)](
        projected, grad.contiguous(), mask, result, grad.numel(), limit, scale, grad.shape[-1], 1024,
    )
    return result
