"""批量 Muon 更新与 AdamW 组合优化器。"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from copy import deepcopy
from itertools import batched

import torch
from ccg_config.versions import MUON_ADAMW_FORMAT
from ccg_contracts.optimizer import OptimizerConfig

from ..master_weights.optimizer import LOW_PRECISION_DTYPES, FP32MasterOptimizer


def _batched_muon_step(optimizer: torch.optim.Optimizer) -> None:
    """合并同形状矩阵的 Newton-Schulz 迭代，逐矩阵归一化，保留原生动量状态。"""
    from torch.optim._muon import _adjust_lr
    from torch.utils._triton import has_triton

    group = optimizer.param_groups[0]
    params, grads, buffers = [], [], []
    optimizer._init_group(group, params, grads, buffers)
    if not params:
        return
    if not has_triton() or any(
        not t.is_cuda or t.dtype != torch.float32 or not t.is_contiguous()
        for tensors in (params, grads, buffers) for t in tensors
    ):
        optimizer.step()
        return
    from .muon_cuda import apply_update, pack_momentum

    buckets = defaultdict(list)
    for param, grad, buffer in zip(params, grads, buffers, strict=True):
        # 打包核按梯度长度原地写动量，恢复的缓冲区必须与参数完全匹配。
        if buffer.shape != param.shape or buffer.device != param.device:
            raise ValueError("Muon momentum buffer shape or device mismatch")
        buckets[param.device, param.shape].append((param, grad, buffer))

    lr = group["lr"]
    a, b, c = group["ns_coefficients"]
    decay = 1.0 - lr * group["weight_decay"]
    for (device, shape), matrices in buckets.items():
        adjusted_lr = _adjust_lr(lr, group["adjust_lr_fn"], shape)
        with torch.cuda.device(device):
            # 打包核会静态展开各矩阵的指针，分批限制深模型的核参数量和临时显存。
            for chunk in batched(matrices, 32):
                weights, gradients, moments = zip(*chunk, strict=True)
                x = pack_momentum(gradients, moments, group["momentum"], group["nesterov"])
                if shape[0] > shape[1]:
                    x = x.mT
                x.div_(x.norm(dim=(-2, -1), keepdim=True).clamp_min(group["eps"]))
                for _ in range(group["ns_steps"]):
                    gram = torch.bmm(x, x.mT)
                    polynomial = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
                    x = torch.baddbmm(x, polynomial, x, beta=a)
                if shape[0] > shape[1]:
                    x = x.mT
                apply_update(weights, x, decay, -adjusted_lr)


class MuonAdamW(torch.optim.Optimizer):
    """组合原生优化器，并向现有调度器暴露两组共享的参数字典。"""

    def __init__(self, muon: torch.optim.Optimizer, adamw: torch.optim.AdamW):
        self._optimizers = (muon, adamw)
        super().__init__([*muon.param_groups, *adamw.param_groups], defaults={})
        self._parameter_contract = [
            {
                "optimizer_name": group["optimizer_name"],
                "parameters": [
                    {"name": name, "shape": list(parameter.shape)}
                    for name, parameter in zip(
                        group["param_names"], group["params"], strict=True,
                    )
                ],
            }
            for group in self.param_groups
        ]
        self._bind_native_state()

    def _bind_native_state(self) -> None:
        """原生 load 会替换分组字典，恢复后必须重新绑定调度器所见的引用。"""
        self.param_groups = [
            group for optimizer in self._optimizers for group in optimizer.param_groups
        ]
        self.state = defaultdict(dict)
        for optimizer in self._optimizers:
            self.state.update(optimizer.state)

    @torch.no_grad()
    def step(self, closure=None):
        """closure 只执行一次，再分别更新互不重叠的两组参数。"""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        muon, adamw = self._optimizers
        if muon.param_groups[0]["params"][0].is_cuda:
            _batched_muon_step(muon)
        else:
            muon.step()
        adamw.step()
        self._bind_native_state()
        return loss

    def state_dict(self) -> dict:
        """分别保存原生状态，额外记录参数名称与形状，防止错组恢复。"""
        return {
            "format": MUON_ADAMW_FORMAT,
            "parameter_contract": deepcopy(self._parameter_contract),
            "muon": self._optimizers[0].state_dict(),
            "adamw": self._optimizers[1].state_dict(),
        }

    def load_state_dict(self, state_dict: Mapping) -> None:
        """拒绝 AdamW 旧状态及结构、顺序不一致的混合优化器状态。"""
        if state_dict.get("format") != MUON_ADAMW_FORMAT:
            raise ValueError("Muon optimizer state format mismatch")
        if state_dict.get("parameter_contract") != self._parameter_contract:
            raise ValueError("Muon optimizer parameter grouping mismatch")
        # 先检查两套状态再执行恢复，避免第二组不匹配时第一组已经被改写。
        for name, expected in zip(("muon", "adamw"), self.param_groups, strict=True):
            native_state = state_dict.get(name)
            if not isinstance(native_state, Mapping) or not isinstance(
                native_state.get("state"), Mapping,
            ):
                raise TypeError(f"Muon optimizer missing {name} state")
            saved_groups = native_state.get("param_groups")
            if not isinstance(saved_groups, list) or len(saved_groups) != 1:
                raise ValueError(f"Muon optimizer {name} grouping mismatch")
            saved_group = saved_groups[0]
            if (
                not isinstance(saved_group, Mapping)
                or saved_group.get("optimizer_name") != name
                or saved_group.get("param_names") != expected["param_names"]
                or not isinstance(saved_group.get("params"), list)
                or len(saved_group["params"]) != len(expected["params"])
            ):
                raise ValueError(f"Muon optimizer {name} grouping mismatch")
        for name, optimizer in zip(("muon", "adamw"), self._optimizers, strict=True):
            optimizer.load_state_dict(dict(state_dict[name]))
        self._bind_native_state()


def build_muon_adamw(
    groups: list[dict],
    optimizer_config: OptimizerConfig,
    *,
    learning_rate: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    muon_class = getattr(torch.optim, "Muon", None)
    if muon_class is None:
        raise RuntimeError("Muon requires a PyTorch version with torch.optim.Muon")

    def build_native(groups: list[dict]) -> torch.optim.Optimizer:
        muon = muon_class(
            [groups[0]], lr=learning_rate, weight_decay=weight_decay,
            momentum=optimizer_config.momentum,
            nesterov=optimizer_config.nesterov,
            ns_steps=optimizer_config.ns_steps,
            adjust_lr_fn=optimizer_config.adjust_lr_fn,
        )
        adamw = torch.optim.AdamW(
            [groups[1]], lr=learning_rate, weight_decay=weight_decay,
        )
        return MuonAdamW(muon, adamw)

    if any(parameter.dtype in LOW_PRECISION_DTYPES for group in groups for parameter in group["params"]):
        return FP32MasterOptimizer(groups, build_native)
    return build_native(groups)
