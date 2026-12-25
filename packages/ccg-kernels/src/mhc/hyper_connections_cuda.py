"""残差混合核，由 CUDA 路径延迟导入，CPU 与导出不依赖 Triton。"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.library import register_autograd, triton_op, wrap_triton
from triton.language.extra.cuda import libdevice


@triton.jit
def _sinkhorn4_kernel(x, output, count, iterations: tl.constexpr, eps: tl.constexpr, block: tl.constexpr):
    token = tl.program_id(0) * block + tl.arange(0, block)
    index = token[:, None] * 16 + tl.arange(0, 16)[None, :]
    mask = token[:, None] < count
    values = tl.reshape(tl.load(x + index, mask, 0.0), (block, 4, 4))
    # 保持 PyTorch FP32 对连续轴和跨行轴各自的归约顺序。
    for i in tl.range(iterations, loop_unroll_factor=1):
        if i > 0:
            ac, bd = tl.split(tl.reshape(values, (block, 4, 2, 2)))
            a, c = tl.split(ac)
            b, d = tl.split(bd)
            values = tl.div_rn(values, ((a + c) + (b + d) + eps)[:, :, None])
        ac, bd = tl.split(tl.reshape(tl.permute(values, 0, 2, 1), (block, 4, 2, 2)))
        a, c = tl.split(ac)
        b, d = tl.split(bd)
        values = tl.div_rn(values, (a + b + c + d + eps)[:, None, :])
    tl.store(output + index, tl.reshape(values, (block, 16)), mask)


def sinkhorn4(values: torch.Tensor, iterations: int, eps: float) -> torch.Tensor:
    """回放保留原生 softmax 和门控，只融合反复的行列归一化。"""
    count = values.numel() // 16
    result = torch.empty_like(values)
    _sinkhorn4_kernel[(triton.cdiv(count, 32),)](values, result, count, iterations, eps, 32, num_warps=1)
    return result


@triton.jit
def _coefficients_kernel(
    mixes, scale, base, pre, post, comb, history, count,
    MULT: tl.constexpr, ITERATIONS: tl.constexpr, EPS: tl.constexpr,
    BLOCK: tl.constexpr, TOKENS: tl.constexpr, SAVE_HISTORY: tl.constexpr,
):
    token = tl.program_id(0) * TOKENS + tl.arange(0, TOKENS)
    token_valid = token < count
    axis = tl.arange(0, BLOCK)
    valid = axis < MULT
    gate_valid = token_valid[:, None] & valid[None, :]
    offset = token * ((MULT + 2) * MULT)
    if not SAVE_HISTORY:
        pre_logits = tl.load(mixes + offset[:, None] + axis[None, :], gate_valid, 0) * tl.load(scale)
        pre_logits += tl.load(base + axis, valid, 0)[None, :]
        post_logits = tl.load(mixes + offset[:, None] + MULT + axis[None, :], gate_valid, 0) * tl.load(scale + 1)
        post_logits += tl.load(base + MULT + axis, valid, 0)[None, :]
        tl.store(pre + token[:, None] * MULT + axis[None, :], tl.sigmoid(pre_logits) + EPS, gate_valid)
        tl.store(post + token[:, None] * MULT + axis[None, :], 2.0 * tl.sigmoid(post_logits), gate_valid)
    indices = axis[:, None] * MULT + axis[None, :]
    spatial_valid = valid[:, None] & valid[None, :]
    matrix_valid = token_valid[:, None, None] & spatial_valid[None, :, :]
    logits = tl.load(mixes + offset[:, None, None] + 2 * MULT + indices[None, :, :], matrix_valid, 0) * tl.load(scale + 2)
    logits += tl.load(base + 2 * MULT + indices, spatial_valid, 0)[None, :, :]
    logits = tl.where(matrix_valid, logits, float("-inf"))
    values = tl.exp(logits - tl.max(logits, 2)[:, :, None])
    values = tl.div_rn(values, tl.sum(values, 2)[:, :, None]) + EPS
    values = tl.where(matrix_valid, values, 0.0)
    stages: tl.constexpr = 2 * ITERATIONS - 1
    for iteration in tl.range(ITERATIONS, loop_unroll_factor=1):
        if iteration > 0:
            if SAVE_HISTORY:
                address = (token[:, None, None] * stages + 2 * iteration - 1) * MULT * MULT + indices[None, :, :]
                tl.store(history + address, values, matrix_valid)
            values = tl.div_rn(values, tl.sum(values, 2)[:, :, None] + EPS)
        if SAVE_HISTORY:
            address = (token[:, None, None] * stages + 2 * iteration) * MULT * MULT + indices[None, :, :]
            tl.store(history + address, values, matrix_valid)
        values = tl.div_rn(values, tl.sum(values, 1)[:, None, :] + EPS)
    if not SAVE_HISTORY:
        tl.store(comb + token[:, None, None] * MULT * MULT + indices[None, :, :], values, matrix_valid)


@triton.jit
def _coefficients_backward_kernel(
    mixes, scale, base, grad_pre, grad_post, grad_comb, history,
    grad_mixes, grad_scale, grad_base, count,
    MULT: tl.constexpr, ITERATIONS: tl.constexpr, EPS: tl.constexpr,
    BLOCK: tl.constexpr, TOKENS: tl.constexpr,
):
    token = tl.program_id(0) * TOKENS + tl.arange(0, TOKENS)
    token_valid = token < count
    axis = tl.arange(0, BLOCK)
    valid = axis < MULT
    gate_valid = token_valid[:, None] & valid[None, :]
    offset = token * ((MULT + 2) * MULT)
    pre_values = tl.load(mixes + offset[:, None] + axis[None, :], gate_valid, 0)
    post_values = tl.load(mixes + offset[:, None] + MULT + axis[None, :], gate_valid, 0)
    pre_gate = tl.sigmoid(pre_values * tl.load(scale) + tl.load(base + axis, valid, 0)[None, :])
    post_gate = tl.sigmoid(post_values * tl.load(scale + 1) + tl.load(base + MULT + axis, valid, 0)[None, :])
    gate_offset = token[:, None] * MULT + axis[None, :]
    dpre = tl.load(grad_pre + gate_offset, gate_valid, 0) * pre_gate * (1.0 - pre_gate)
    dpost = tl.load(grad_post + gate_offset, gate_valid, 0) * 2.0 * post_gate * (1.0 - post_gate)
    tl.store(grad_mixes + offset[:, None] + axis[None, :], dpre * tl.load(scale), gate_valid)
    tl.store(grad_mixes + offset[:, None] + MULT + axis[None, :], dpost * tl.load(scale + 1), gate_valid)
    tl.store(grad_base + offset[:, None] + axis[None, :], dpre, gate_valid)
    tl.store(grad_base + offset[:, None] + MULT + axis[None, :], dpost, gate_valid)
    tl.store(grad_scale + token * 3, tl.sum(dpre * pre_values, 1), token_valid)
    tl.store(grad_scale + token * 3 + 1, tl.sum(dpost * post_values, 1), token_valid)
    indices = axis[:, None] * MULT + axis[None, :]
    spatial_valid = valid[:, None] & valid[None, :]
    matrix_valid = token_valid[:, None, None] & spatial_valid[None, :, :]
    gradient = tl.load(grad_comb + token[:, None, None] * MULT * MULT + indices[None, :, :], matrix_valid, 0)
    stages: tl.constexpr = 2 * ITERATIONS - 1
    # 仅反向临时重算每步输入；前向上下文不保留逐轮矩阵。
    for reverse in tl.range(stages, loop_unroll_factor=1):
        stage = stages - 1 - reverse
        address = (token[:, None, None] * stages + stage) * MULT * MULT + indices[None, :, :]
        values = tl.load(history + address, matrix_valid, 0)
        if stage % 2 == 0:
            column_total = tl.sum(values, 1)[:, None, :] + EPS
            column_normalized = tl.div_rn(values, column_total)
            gradient = tl.div_rn(gradient - tl.sum(gradient * column_normalized, 1)[:, None, :], column_total)
        else:
            row_total = tl.sum(values, 2)[:, :, None] + EPS
            row_normalized = tl.div_rn(values, row_total)
            gradient = tl.div_rn(gradient - tl.sum(gradient * row_normalized, 2)[:, :, None], row_total)
        gradient = tl.where(matrix_valid, gradient, 0.0)
    raw = tl.load(mixes + offset[:, None, None] + 2 * MULT + indices[None, :, :], matrix_valid, 0)
    logits = raw * tl.load(scale + 2) + tl.load(base + 2 * MULT + indices, spatial_valid, 0)[None, :, :]
    logits = tl.where(matrix_valid, logits, float("-inf"))
    probability = tl.exp(logits - tl.max(logits, 2)[:, :, None])
    probability = tl.div_rn(probability, tl.sum(probability, 2)[:, :, None])
    probability = tl.where(matrix_valid, probability, 0.0)
    dlogits = probability * (gradient - tl.sum(gradient * probability, 2)[:, :, None])
    tl.store(grad_mixes + offset[:, None, None] + 2 * MULT + indices[None, :, :], dlogits * tl.load(scale + 2), matrix_valid)
    tl.store(grad_base + offset[:, None, None] + 2 * MULT + indices[None, :, :], dlogits, matrix_valid)
    tl.store(grad_scale + token * 3 + 2, tl.sum(tl.sum(dlogits * raw, 2), 1), token_valid)


@triton_op("ffxiv_ccg::hc_coefficients", mutates_args={})
def hc_coefficients(
    mixes: torch.Tensor, scale: torch.Tensor, base: torch.Tensor,
    mult: int, iterations: int, eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    count = mixes.numel() // ((mult + 2) * mult)
    shape = mixes.shape[:-1]
    pre = mixes.new_empty((*shape, mult))
    post = torch.empty_like(pre)
    comb = mixes.new_empty((*shape, mult, mult))
    wrap_triton(_coefficients_kernel)[(triton.cdiv(count, 4),)](
        mixes, scale, base, pre, post, comb, comb, count,
        mult, iterations, eps, triton.next_power_of_2(mult), 4, False,
        num_warps=2, enable_fp_fusion=False,
    )
    return pre, post, comb


@triton_op("ffxiv_ccg::hc_coefficients_backward", mutates_args={})
def _hc_coefficients_backward(
    mixes: torch.Tensor, scale: torch.Tensor, base: torch.Tensor,
    grad_pre: torch.Tensor, grad_post: torch.Tensor, grad_comb: torch.Tensor,
    mult: int, iterations: int, eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    count = mixes.numel() // ((mult + 2) * mult)
    history = mixes.new_empty((count, 2 * iterations - 1, mult, mult))
    grad_mixes = torch.empty_like(mixes)
    partial_base = torch.empty_like(mixes)
    partial_scale = mixes.new_empty((count, 3))
    block = triton.next_power_of_2(mult)
    wrap_triton(_coefficients_kernel)[(triton.cdiv(count, 4),)](
        mixes, scale, base, history, history, history, history, count,
        mult, iterations, eps, block, 4, True, num_warps=2, enable_fp_fusion=False,
    )
    wrap_triton(_coefficients_backward_kernel)[(triton.cdiv(count, 4),)](
        mixes, scale, base, grad_pre.contiguous(), grad_post.contiguous(), grad_comb.contiguous(),
        history, grad_mixes, partial_scale, partial_base, count, mult, iterations, eps, block, 4,
        num_warps=2, enable_fp_fusion=False,
    )
    return grad_mixes, partial_scale.sum(0), partial_base.flatten(0, -2).sum(0)


def _setup_context(ctx, inputs, output):
    mixes, scale, base, ctx.mult, ctx.iterations, ctx.eps = inputs
    ctx.save_for_backward(mixes, scale, base)


def _backward(ctx, grad_pre, grad_post, grad_comb):
    mixes, scale, base = ctx.saved_tensors
    gradients = _hc_coefficients_backward(
        mixes, scale, base, grad_pre, grad_post, grad_comb, ctx.mult, ctx.iterations, ctx.eps,
    )
    return *gradients, None, None, None


register_autograd("ffxiv_ccg::hc_coefficients", _backward, setup_context=_setup_context)


@triton.jit
def _projection_input_grad(
    streams, weight, grad_linear, rms_grad, residual, grad_streams, count,
    WIDTH: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr,
):
    # 四路混合的 24 个系数补齐到 32，直接合并投影和 RMS 两路输入梯度。
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.program_id(1) * COLS + tl.arange(0, COLS)
    k = tl.arange(0, 32)
    valid = row < count
    offset = row[:, None] * WIDTH + col[None, :]
    mask = valid[:, None] & (col[None, :] < WIDTH)
    x = tl.load(streams + offset, mask, 0.0).to(tl.float32)
    scale = tl.load(rms_grad + row, valid, 0.0)
    dy = tl.load(grad_linear + row[:, None] * 24 + k[None, :], valid[:, None] & (k[None, :] < 24), 0.0)
    w = tl.load(weight + k[:, None] * WIDTH + col[None, :], (k[:, None] < 24) & (col[None, :] < WIDTH), 0.0)
    dx = tl.dot(dy, w, input_precision="ieee") + x * scale[:, None]
    if residual is not None:
        # 保留原图中输入梯度先舍入再与残差支路相加的顺序。
        dx = dx.to(tl.bfloat16).to(tl.float32)
        dx += tl.load(residual + offset, mask, 0.0).to(tl.float32)
    tl.store(grad_streams + offset, dx, mask)


@triton.jit
def _projection_weight_grad(
    streams, grad, partial, count, WIDTH: tl.constexpr, SPLIT: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr,
):
    # 分组读取原始 BF16 流，寄存器中转 FP32，省去整份四路流的 FP32 临时副本。
    group = tl.program_id(1)
    col = tl.program_id(0) * COLS + tl.arange(0, COLS)
    k = tl.arange(0, 32)
    acc = tl.full((32, COLS), 0.0, tl.float32)
    for block in range(group, tl.cdiv(count, ROWS), SPLIT):
        row = block * ROWS + tl.arange(0, ROWS)
        valid = row[:, None] < count
        dy = tl.load(grad + row[:, None] * 24 + k[None, :], valid & (k[None, :] < 24), 0.0)
        x = tl.load(streams + row[:, None] * WIDTH + col[None, :], valid & (col[None, :] < WIDTH), 0.0).to(tl.float32)
        acc = tl.dot(tl.trans(dy), x, acc, input_precision="ieee")
    tl.store(partial + (group * 24 + k[:, None]) * WIDTH + col[None, :], acc, (k[:, None] < 24) & (col[None, :] < WIDTH))


@torch.compile(fullgraph=True, dynamic=True)
def _project_streams(streams, weight, eps):
    torch._dynamo.mark_static(streams, -2)
    torch._dynamo.mark_static(streams, -1)
    flat = streams.flatten(-2).float()
    inv = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + eps)
    linear = torch.nn.functional.linear(flat, weight)
    return linear * inv, linear, inv


@torch.compile(fullgraph=True, dynamic=True)
def _projection_grads(grad, linear, inv, width):
    torch._dynamo.mark_static(grad, -1)
    # 每个 token 只需一个 RMS 梯度系数，最后的乘法放到写回输入梯度时做。
    return grad * inv, -(grad * linear).sum(dim=-1, keepdim=True) * inv.pow(3) / width


class ProjectStreams(torch.autograd.Function):
    """只保留原始流、权重和每个 token 的 24 个投影与一个倒 RMS。"""

    @staticmethod
    def forward(ctx, streams, weight, eps):
        ctx.set_materialize_grads(False)
        mixes, linear, inv = _project_streams(streams, weight, eps)
        ctx.save_for_backward(streams, weight, linear, inv)
        return mixes, streams

    @staticmethod
    def backward(ctx, grad, residual):
        if grad is None:
            return residual, None, None
        streams, weight, linear, inv = ctx.saved_tensors
        width = weight.shape[1]
        with torch.autocast("cuda", enabled=False, cache_enabled=False):
            grad_linear, rms_grad = _projection_grads(grad, linear, inv, width)
            grad_linear = grad_linear.reshape(-1, 24).contiguous()
            count = grad_linear.shape[0]
            grad_streams = torch.empty_like(streams)
            blocks = triton.cdiv(width, 64)
            _projection_input_grad[(triton.cdiv(count, 128), blocks)](
                streams, weight, grad_linear, rms_grad, None if residual is None else residual.contiguous(),
                grad_streams, count, width, 128, 64,
            )
            # 固定分组数和归约顺序，短序列的空组贡献零，无需按尾批长度重新编译。
            groups = 16
            partial = weight.new_empty((groups, 24, width))
            _projection_weight_grad[(blocks, groups)](
                streams, grad_linear, partial, count, width, groups, 32, 64,
            )
            grad_weight = partial.sum(0)
        return grad_streams, grad_weight, None


@triton.jit
def _norm_grad(x, grad, eps, D: tl.constexpr):
    inv = libdevice.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    dot = tl.sum(grad * x, axis=0)
    coeff = (dot * -0.5) * ((inv * inv) * inv) * (1. / D)
    return grad * inv + coeff * (2. * x)


@triton.jit
def _initial_backward(x, dy, dx, residual, rms_grad, eps, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < D
    index = row * D + col
    values = tl.load(x + index, valid, 0.)
    grad = tl.load(dy + index, valid, 0.).to(tl.float32)
    # dx 为投影梯度的新分配结果，直接累加两处 RMS 和四路残差。
    result = tl.load(dx + index, valid, 0.) + 4. * tl.load(rms_grad + row) * values
    result += _norm_grad(values, grad, eps, D)
    for i in tl.static_range(4):
        result += tl.load(residual + (row * 4 + i) * D + col, valid, 0.)
    tl.store(dx + index, result, valid)


class InitialStreams(torch.autograd.Function):
    """输入相同的四路共享输入梯度矩阵乘，四份权重梯度也只计算一次。"""

    @staticmethod
    def forward(ctx, layer, tokens, pre, norm, weight):
        streams = tokens.unsqueeze(-2).expand(-1, -1, 4, -1)
        ctx.eps = norm.eps if norm.eps is not None else torch.finfo(torch.float32).eps
        read = layer._compiled_collapse(streams, pre, norm, torch.float32)
        mixes, linear, inv = _project_streams(streams, weight, layer.norm_eps)
        ctx.save_for_backward(tokens, weight, linear, inv)
        return read, mixes, streams

    @staticmethod
    def backward(ctx, dy, grad, residual):
        tokens, weight, linear, inv = ctx.saved_tensors
        width = tokens.shape[-1]
        with torch.autocast("cuda", enabled=False, cache_enabled=False):
            grad_linear, rms_grad = _projection_grads(grad, linear, inv, 4 * width)
            grad_linear = grad_linear.flatten(0, 1)
            dx = grad_linear @ weight.unflatten(1, (4, width)).sum(1)
            dw = (grad_linear.T @ tokens.flatten(0, 1)).repeat(1, 4)
            _initial_backward[(grad_linear.shape[0],)](
                tokens, dy.contiguous(), dx, residual.contiguous(), rms_grad, ctx.eps,
                width, triton.next_power_of_2(width), num_warps=4, enable_fp_fusion=False,
            )
        return None, dx.view_as(tokens), None, None, dw


@triton.jit
def _read_backward(x, pre, dy, residual, dx, dpre, eps, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < D
    base = row * 4 * D + col
    offset = row * 4
    p0 = tl.load(pre + offset)
    p1 = tl.load(pre + offset + 1)
    p2 = tl.load(pre + offset + 2)
    p3 = tl.load(pre + offset + 3)
    x0 = tl.load(x + base, valid, 0.).to(tl.float32)
    x1 = tl.load(x + base + D, valid, 0.).to(tl.float32)
    x2 = tl.load(x + base + 2 * D, valid, 0.).to(tl.float32)
    x3 = tl.load(x + base + 3 * D, valid, 0.).to(tl.float32)
    g = tl.load(dy + row * D + col, valid, 0.).to(tl.float32)

    # 先按原顺序重算四路读流与 RMSNorm，保留原前反向到残差精度的两次舍入。
    z = ((p0 * x0 + p1 * x1) + p2 * x2) + p3 * x3
    z = z.to(tl.bfloat16).to(tl.float32)
    dz = _norm_grad(z, g, eps, D).to(tl.bfloat16).to(tl.float32)

    streams = (x0, x1, x2, x3)
    weights = (p0, p1, p2, p3)
    for i in tl.static_range(4):
        tl.store(dpre + offset + i, tl.sum(dz * streams[i], axis=0))
        part = dz * weights[i]
        if residual is not None:
            # 原图的加法发生在读流梯度已经回写 BF16 之后。
            part = part.to(tl.bfloat16).to(tl.float32)
            part += tl.load(residual + base + i * D, valid, 0.).to(tl.float32)
        tl.store(dx + base + i * D, part, valid)


class ReadStreams(torch.autograd.Function):
    """读流和残差返回同一输入的两条分支，反向直接合并梯度。"""

    @staticmethod
    def forward(ctx, layer, x, pre, norm, dtype):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, pre)
        ctx.eps = norm.eps if norm.eps is not None else torch.finfo(torch.float32).eps
        with torch.autocast("cuda", enabled=False, cache_enabled=False):
            y = layer._compiled_collapse(x, pre, norm, dtype)
        # 供后续只读路径使用，同一份存储，不在梯度或输入上做原地写。
        return y, x

    @staticmethod
    def backward(ctx, dy, residual):
        if dy is None:
            return None, residual, None, None, None
        x, pre = ctx.saved_tensors
        dx = torch.empty_like(x)
        dpre = torch.empty_like(pre)
        width = x.shape[-1]
        _read_backward[(x.numel() // (4 * width),)](
            x, pre, dy.contiguous(), None if residual is None else residual.contiguous(), dx, dpre,
            ctx.eps, width, triton.next_power_of_2(width), num_warps=4, enable_fp_fusion=False,
        )
        return None, dx, dpre, None, None


@triton.jit
def _combine_backward(
    dy, x, out, comb, post, dx, dout, dcomb, dpost,
    D: tl.constexpr, BLOCK: tl.constexpr, EXPANDED: tl.constexpr,
):
    token = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < D
    base = token * 4 * D + col
    g0 = tl.load(dy + base, valid, 0.).to(tl.float32)
    g1 = tl.load(dy + base + D, valid, 0.).to(tl.float32)
    g2 = tl.load(dy + base + 2 * D, valid, 0.).to(tl.float32)
    g3 = tl.load(dy + base + 3 * D, valid, 0.).to(tl.float32)

    # 子层输出与四路旧残差共享同一个雅可比矩阵的计算，差别仅是权重和地址。
    for i in tl.static_range(5):
        if i == 4:
            weights = post + token * 4
            dweights = dpost + token * 4
            values = tl.load(out + token * D + col, valid, 0.).to(tl.float32)
        else:
            weights = comb + token * 16 + i * 4
            dweights = dcomb + token * 16 + i * 4
            if EXPANDED:
                values = tl.load(x + token * D + col, valid, 0.).to(tl.float32)
            else:
                values = tl.load(x + base + i * D, valid, 0.).to(tl.float32)
        grad = g0 * tl.load(weights) + g1 * tl.load(weights + 1)
        grad += g2 * tl.load(weights + 2)
        grad += g3 * tl.load(weights + 3)
        if i == 4:
            tl.store(dout + token * D + col, grad, valid)
        else:
            # 首层 x 虽然是零步长，但其四路梯度独立，交给 ExpandBackward 聚合。
            tl.store(dx + base + i * D, grad, valid)
        tl.store(dweights, tl.sum(values * g0, axis=0))
        tl.store(dweights + 1, tl.sum(values * g1, axis=0))
        tl.store(dweights + 2, tl.sum(values * g2, axis=0))
        tl.store(dweights + 3, tl.sum(values * g3, axis=0))


class CombineStreams(torch.autograd.Function):
    """一次读入四路上游梯度，同时求子层输出、残差和两组混合系数的梯度。"""

    @staticmethod
    def forward(ctx, layer, output, residual, post, comb):
        ctx.save_for_backward(output, residual, post, comb)
        with torch.autocast("cuda", enabled=False, cache_enabled=False):
            return layer._compiled_combine(output, residual, post, comb)

    @staticmethod
    def backward(ctx, dy):
        output, residual, post, comb = ctx.saved_tensors
        width = output.shape[-1]
        count = output.numel() // width
        dout = torch.empty_like(output)
        dres = torch.empty_like(residual, memory_format=torch.contiguous_format)
        dpost = torch.empty_like(post)
        dcomb = torch.empty_like(comb)
        expanded = residual.stride(-2) == 0
        _combine_backward[(count,)](
            dy.contiguous(), residual, output, comb, post, dres, dout, dcomb, dpost,
            width, triton.next_power_of_2(width), expanded, num_warps=2 if expanded else 4,
        )
        return None, dout, dres, dpost, dcomb
