"""四路残差流的动态混合与 Sinkhorn 约束。"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint


class HyperConnections(nn.Module):
    """每个子层独立生成 pre/post 和近似双随机的残差混合矩阵。"""

    norm_eps = 1e-20

    def __init__(
        self,
        d_model: int,
        *,
        hc_mult: int = 4,
        hc_sinkhorn_iters: int = 20,
        hc_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hc_mult = hc_mult
        self.hc_sinkhorn_iters = hc_sinkhorn_iters
        self.hc_eps = hc_eps
        mix_dim = (2 + hc_mult) * hc_mult
        self.fn = nn.Parameter(torch.empty(mix_dim, hc_mult * d_model, dtype=torch.float32))
        self.base = nn.Parameter(torch.empty(mix_dim, dtype=torch.float32))
        self.scale = nn.Parameter(torch.empty(3, dtype=torch.float32))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """从近似平均读入、单位残差传递开始，并保留动态投影的梯度。"""
        nn.init.xavier_uniform_(self.fn)
        nn.init.constant_(self.scale, 0.01)
        with torch.no_grad():
            self.base.zero_()
            self.base[:self.hc_mult].fill_(-math.log(self.hc_mult - 1))
            self.base[2 * self.hc_mult:].view(self.hc_mult, self.hc_mult).copy_(
                4.0 * torch.eye(self.hc_mult, device=self.base.device, dtype=self.base.dtype),
            )

    def expand(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """复制输入流，首个子层只读取第一路。"""
        streams = tokens.unsqueeze(-2).expand(-1, -1, self.hc_mult, -1)
        # 首层是固定选择器；先用 bool 构造，避免 ONNX 物化 FP32 scatter 更新块。
        pre_mix = tokens.new_zeros((*tokens.shape[:2], self.hc_mult), dtype=torch.bool)
        pre_mix[..., 0] = True
        return streams, pre_mix.float()

    def _can_fuse_streams(self, streams: torch.Tensor) -> bool:
        # 大批次的四路连续流适合分块，首层 expand 和末层少量读出走原路径。
        return (
            streams.is_cuda and self.training and torch.is_grad_enabled() and not torch.onnx.is_in_onnx_export()
            and self.hc_mult == 4 and streams.dtype == torch.bfloat16 and streams.is_contiguous()
            and streams.shape[-2:] == (4, self.fn.shape[1] // 4)
            and streams.numel() >= 256 * self.fn.shape[1]
        )

    def mixes(self, streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """生成系数，单独使用时不需要残差分支。"""
        return self.mixes_with_residual(streams)[:3]

    def mixes_with_residual(self, streams: torch.Tensor):
        """返回混合系数及原流，允许投影反向在写回时累加后续分支的梯度。"""
        if streams.is_cuda and self.training and torch.is_grad_enabled() and not torch.onnx.is_in_onnx_export():
            # 在捕获前注册系数算子，CPU 和导出路径不加载 Triton。
            from .hyper_connections_cuda import ProjectStreams, hc_coefficients

            if self._can_fuse_streams(streams) and self.fn.dtype == torch.float32 and self.fn.is_contiguous():
                with torch.autocast("cuda", enabled=False, cache_enabled=False):
                    mixes, residual = ProjectStreams.apply(streams, self.fn, self.norm_eps)
                    coeffs = hc_coefficients(mixes, self.scale, self.base, 4, self.hc_sinkhorn_iters, self.hc_eps)
                    return *coeffs, residual
        return *self._recompute(self._mixes, self._compiled_mixes, streams), streams

    def initial_projection(self, tokens, pre_mix, norm):
        """首层只读第一路，投影和残差的反向可直接归约到广播前的输入。"""
        if not (
            self.training and torch.is_grad_enabled() and tokens.is_cuda and torch.is_autocast_enabled("cuda")
            and self.hc_mult == 4 and tokens.dtype == torch.float32 and tokens.is_contiguous()
            and tokens.shape[-1] * self.hc_mult == self.fn.shape[1] and tokens.numel() >= 256 * tokens.shape[-1]
            and self.fn.dtype == torch.float32 and isinstance(norm, nn.RMSNorm) and norm.weight is None
        ):
            return None
        from .hyper_connections_cuda import InitialStreams, hc_coefficients

        with torch.autocast("cuda", enabled=False, cache_enabled=False):
            read, mixes, streams = InitialStreams.apply(self, tokens, pre_mix, norm, self.fn)
            coeffs = hc_coefficients(mixes, self.scale, self.base, 4, self.hc_sinkhorn_iters, self.hc_eps)
        return read, *coeffs, streams

    def collapse_with_residual(self, streams: torch.Tensor, pre_mix: torch.Tensor, norm, *, packed=False):
        """读流后保留独立的残差分支，合并无参数 RMSNorm 和读流反向。"""
        if (
            self._can_fuse_streams(streams) and torch.is_autocast_enabled("cuda")
            and pre_mix.is_contiguous() and pre_mix.dtype == torch.float32 and pre_mix.shape == streams.shape[:-1]
            and isinstance(norm, nn.RMSNorm) and norm.weight is None
        ):
            from .hyper_connections_cuda import ReadStreams

            # 压紧训练中下一步直接做 AMP 投影，归一化统计保留 FP32，仅融合输出转换。
            dtype = torch.get_autocast_dtype("cuda") if packed else torch.float32
            return ReadStreams.apply(self, streams, pre_mix, norm, dtype)
        return self.collapse(streams, pre_mix, norm), streams

    def _recompute(self, operation, compiled_operation, *inputs):
        if self.training and torch.is_grad_enabled() and not torch.onnx.is_in_onnx_export():
            if inputs[0].is_cuda:
                # 编译入口也关闭 AMP，确保 AOT 反向的投影矩阵乘继续使用 FP32。
                with torch.autocast(device_type=inputs[0].device.type, enabled=False, cache_enabled=False):
                    return compiled_operation(*inputs)
            return checkpoint(operation, *inputs, use_reentrant=False, preserve_rng_state=False)
        return operation(*inputs)

    @torch.compile(fullgraph=True, dynamic=True)
    def _compiled_mixes(self, streams: torch.Tensor):
        # 流数和通道宽度固定，仅批次和长度随输入变化。
        torch._dynamo.mark_static(streams, -2)
        torch._dynamo.mark_static(streams, -1)
        return checkpoint(self._mixes, streams, True, use_reentrant=False, preserve_rng_state=False)

    def _mixes(self, streams: torch.Tensor, fused: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """在 FP32 中生成系数，Sinkhorn 顺序与参考实现保持一致。"""
        with torch.autocast(device_type=streams.device.type, enabled=False):
            flat = streams.flatten(-2).float()
            inv_rms = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + self.norm_eps)
            mixes = F.linear(flat, self.fn.float()) * inv_rms
            if fused:
                from .hyper_connections_cuda import hc_coefficients

                return hc_coefficients(mixes, self.scale, self.base, self.hc_mult,
                                       self.hc_sinkhorn_iters, self.hc_eps)
            mult = self.hc_mult
            pre = torch.sigmoid(mixes[..., :mult] * self.scale[0] + self.base[:mult]) + self.hc_eps
            post = 2 * torch.sigmoid(mixes[..., mult:2 * mult] * self.scale[1] + self.base[mult:2 * mult])
            logits = (mixes[..., 2 * mult:] * self.scale[2] + self.base[2 * mult:]).unflatten(-1, (mult, mult))
            comb = logits.softmax(dim=-1) + self.hc_eps
            if mult == 4 and comb.is_cuda and torch.is_inference_mode_enabled() and not torch.onnx.is_in_onnx_export():
                from .hyper_connections_cuda import sinkhorn4

                return pre, post, sinkhorn4(comb, self.hc_sinkhorn_iters, self.hc_eps)
            comb = comb / (comb.sum(dim=-2, keepdim=True) + self.hc_eps)
            for _ in range(self.hc_sinkhorn_iters - 1):
                comb = comb / (comb.sum(dim=-1, keepdim=True) + self.hc_eps)
                comb = comb / (comb.sum(dim=-2, keepdim=True) + self.hc_eps)
        return pre, post, comb

    def collapse(self, streams: torch.Tensor, pre_mix: torch.Tensor, norm=None) -> torch.Tensor:
        """融合读流与可选归一化，重算时只保存原始流和 pre。"""
        # CUDA AMP 的 RMSNorm 会提升到 FP32；保留读流先转回原 dtype 的舍入。
        norm_dtype = torch.float32 if norm is not None and streams.is_cuda and torch.is_autocast_enabled("cuda") else streams.dtype
        return self._recompute(self._collapse, self._compiled_collapse, streams, pre_mix, norm, norm_dtype)

    # 避免 joint graph 把 FP32→低精度→FP32 的必要舍入当作冗余转换删除。
    @torch.compile(fullgraph=True, dynamic=True,
                   options={"emulate_precision_casts": True, "use_joint_graph_passes": False})
    def _compiled_collapse(self, streams: torch.Tensor, pre_mix: torch.Tensor, norm, norm_dtype):
        torch._dynamo.mark_static(streams, -2)
        torch._dynamo.mark_static(streams, -1)
        return checkpoint(self._collapse, streams, pre_mix, norm, norm_dtype, True,
                          use_reentrant=False, preserve_rng_state=False)

    def _collapse(self, streams: torch.Tensor, pre_mix: torch.Tensor, norm=None, norm_dtype=None,
                  fused: bool = False) -> torch.Tensor:
        """使用上一子层传出的 pre 加权读取残差流。"""
        with torch.autocast(device_type=streams.device.type, enabled=False):
            if fused:
                # 小流轴展开成逐元素乘加，读流可直接进入同一核的特征维归约。
                output = sum(weight.unsqueeze(-1) * stream.float() for weight, stream in
                             zip(pre_mix.unbind(-1), streams.unbind(-2), strict=True))
            else:
                output = (pre_mix.unsqueeze(-1) * streams.float()).sum(dim=-2)
        output = output.to(streams.dtype)
        if norm is None:
            return output
        output = output.to(norm_dtype)
        if fused:
            # 原生融合 RMSNorm 会物化输入；展开同一公式才能与加权读流融合。
            values = output if output.dtype == torch.float64 else output.float()
            eps = norm.eps if norm.eps is not None else torch.finfo(values.dtype).eps
            values = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + eps)
            if norm.weight is not None:
                values = values * norm.weight
            return values.to(output.dtype)
        return norm(output)

    def combine(self, output: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        """重算 FP32 混合副本，训练只保存原始流、子层输出和系数。"""
        if (
            self.hc_mult == 4 and output.is_cuda and self.training and torch.is_grad_enabled()
            and not torch.onnx.is_in_onnx_export() and output.is_contiguous()
            and post.is_contiguous() and comb.is_contiguous()
            and (residual.is_contiguous() or
                 (residual.stride(-2) == 0 and residual.select(-2, 0).is_contiguous()))
        ):
            from .hyper_connections_cuda import CombineStreams

            return CombineStreams.apply(self, output, residual, post, comb)
        return self._recompute(self._combine, self._compiled_combine, output, residual, post, comb)

    @torch.compile(fullgraph=True, dynamic=True)
    def _compiled_combine(self, output: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor):
        torch._dynamo.mark_static(residual, -2)
        torch._dynamo.mark_static(residual, -1)
        return checkpoint(self._combine, output, residual, post, comb, True, use_reentrant=False, preserve_rng_state=False)

    def _combine(
        self, output: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor,
        fused: bool = False,
    ) -> torch.Tensor:
        """按源流到目标流混合旧残差，并分配当前子层输出。"""
        with torch.autocast(device_type=output.device.type, enabled=False):
            if fused:
                # 展开短流轴，让编译器直接生成逐元素乘加，避免大张量的跨流归约。
                mixed = sum(weights.unsqueeze(-1) * stream.float().unsqueeze(-2)
                            for weights, stream in zip(comb.unbind(-2), residual.unbind(-2), strict=True))
            else:
                mixed = torch.matmul(comb.transpose(-1, -2), residual.float())
            mixed = mixed + post.unsqueeze(-1) * output.float().unsqueeze(-2)
        return mixed.to(output.dtype)
