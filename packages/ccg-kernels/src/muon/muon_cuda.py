"""CUDA Muon 的动量打包与权重写回，仅在支持 Triton 的训练设备上加载。"""

import torch
import triton
import triton.language as tl


@triton.jit
def _matrix(pointers, index):
    ptr = pointers[0]
    for i in tl.static_range(1, len(pointers)):
        ptr = tl.where(index == i, pointers[i], ptr)
    return ptr


@triton.jit
def _lerp(x, y, weight):
    # 与原生 lerp 保持相同的分支与 FP32 舍入顺序。
    return tl.where(tl.abs(weight) < 0.5, tl.fma(y - x, weight, x), tl.fma(x - y, 1.0 - weight, y))


@triton.jit
def _pack(grads, buffers, packed, weight, momentum, N: tl.constexpr, BLOCK: tl.constexpr, NESTEROV: tl.constexpr):
    i = tl.program_id(1)
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < N
    grad = tl.load(_matrix(grads, i) + offsets, mask, 0.0)
    ptr = _matrix(buffers, i) + offsets
    buf = _lerp(tl.load(ptr, mask, 0.0), grad, weight)
    tl.store(ptr, buf, mask)
    if NESTEROV:
        buf = _lerp(grad, buf, momentum)
    tl.store(packed + i * N + offsets, buf, mask)


@triton.jit
def _update(weights, updates, decay, alpha, R: tl.constexpr, C: tl.constexpr, SR: tl.constexpr, SC: tl.constexpr):
    # NS 对高矩阵使用转置视图，按真实步幅读取，避免回写前复制整个批次。
    i = tl.program_id(1)
    tile = tl.program_id(0)
    row = tile // tl.cdiv(C, 32) * 32 + tl.arange(0, 32)
    col = tile % tl.cdiv(C, 32) * 32 + tl.arange(0, 32)
    mask = (row[:, None] < R) & (col[None, :] < C)
    ptr = _matrix(weights, i) + row[:, None] * C + col[None, :]
    delta = tl.load(updates + i * R * C + row[:, None] * SR + col[None, :] * SC, mask, 0.0)
    value = tl.load(ptr, mask, 0.0)
    tl.store(ptr, tl.fma(delta.to(tl.float32), alpha, value * decay), mask)


def pack_momentum(grads, buffers, momentum, nesterov):
    size = grads[0].numel()
    packed = grads[0].new_empty((len(grads), *grads[0].shape), dtype=torch.bfloat16)
    _pack[(triton.cdiv(size, 1024), len(grads))](
        grads, buffers, packed, 1.0 - momentum, float(momentum), size, 1024, nesterov,
    )
    torch.autograd.graph.increment_version(buffers)
    return packed


def apply_update(weights, updates, decay, alpha):
    rows, cols = weights[0].shape
    grid = (triton.cdiv(rows, 32) * triton.cdiv(cols, 32), len(weights))
    _update[grid](weights, updates, decay, alpha, rows, cols, *updates.stride()[-2:])
    torch.autograd.graph.increment_version(weights)
