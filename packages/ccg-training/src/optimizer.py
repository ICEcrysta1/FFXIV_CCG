"""训练优化器装配：主干矩阵使用 Muon，其余参数保留 AdamW。"""

from __future__ import annotations

import logging
from collections import defaultdict

from ccg_contracts.optimizer import OptimizerConfig
from ccg_kernels.adamw.optimizer import build_adamw
from ccg_kernels.muon.optimizer import build_muon_adamw
from ccg_kernels.pytorch.backend import nn, torch

logger = logging.getLogger(__name__)


def _muon_parameter_names(model: nn.Module) -> set[str]:
    """只选择 Transformer 层内已知 attention/FFN 的线性权重。"""
    names: set[str] = set()
    layers = getattr(getattr(model, "encoder", None), "layers", None)
    if not isinstance(layers, nn.Module):
        return names
    for layer_name, layer in layers.named_children():
        prefix = f"encoder.layers.{layer_name}"
        attention = getattr(layer, "self_attn", None)
        if isinstance(attention, nn.Module):
            for module_name, module in attention.named_modules():
                if isinstance(module, nn.Linear):
                    path = f".{module_name}" if module_name else ""
                    names.add(f"{prefix}.self_attn{path}.weight")
            if isinstance(attention, nn.MultiheadAttention):
                # 原生 MHA 的 Q/K/V 并非 Linear 子模块，需显式处理其投影权重。
                for projection in (
                    "in_proj_weight", "q_proj_weight", "k_proj_weight", "v_proj_weight",
                ):
                    if getattr(attention, projection, None) is not None:
                        names.add(f"{prefix}.self_attn.{projection}")
        for projection in ("linear1", "linear2", "gate_proj"):
            if isinstance(getattr(layer, projection, None), nn.Linear):
                names.add(f"{prefix}.{projection}.weight")
    return names


def _parameter_groups(model: nn.Module) -> tuple[dict, dict]:
    """按参数身份去重，并让与 embedding 等共享的权重保守留在 AdamW。"""
    allowed_names = _muon_parameter_names(model)
    aliases: dict[int, set[str]] = defaultdict(set)
    for name, parameter in model.named_parameters(remove_duplicate=False):
        aliases[id(parameter)].add(name)
    groups = tuple(
        {"params": [], "param_names": [], "optimizer_name": name}
        for name in ("muon", "adamw")
    )
    for name, parameter in model.named_parameters():
        use_muon = parameter.ndim == 2 and aliases[id(parameter)] <= allowed_names
        group = groups[0 if use_muon else 1]
        group["params"].append(parameter)
        group["param_names"].append(name)
    if not groups[0]["params"]:
        raise ValueError("Muon requires attention/FFN matrices under encoder.layers")
    return groups


def build_optimizer(
    model: nn.Module,
    optimizer_config: OptimizerConfig,
    *,
    learning_rate: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    """统一算法分组；低精度模型通过 FP32 主权重累计更新。"""
    if optimizer_config.name == "adamw":
        return build_adamw(model, learning_rate=learning_rate, weight_decay=weight_decay)
    if optimizer_config.name != "muon":
        raise ValueError(f"unsupported optimizer: {optimizer_config.name}")
    muon_group, adamw_group = _parameter_groups(model)
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    for group in (muon_group, adamw_group):
        count = sum(parameter.numel() for parameter in group["params"])
        logger.info(
            "优化器分组: optimizer=%s tensors=%d parameters=%d proportion=%.4f%%",
            group["optimizer_name"], len(group["params"]), count,
            100.0 * count / total_parameters,
        )
    logger.info(
        "Muon 参数: momentum=%s nesterov=%s ns_steps=%s adjust_lr_fn=%s",
        optimizer_config.momentum, optimizer_config.nesterov,
        optimizer_config.ns_steps, optimizer_config.adjust_lr_fn,
    )
    return build_muon_adamw(
        [muon_group, adamw_group], optimizer_config,
        learning_rate=learning_rate, weight_decay=weight_decay,
    )
