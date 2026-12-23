"""在当前编码器上串行预热编译路径与 CUDA 图。"""

import logging
import time

import torch
from ccg_contracts.training import RunConfig
from torch import nn

from ..causal.encoder import capture_training_graph, run_causal_encoder
from ..pytorch.execution import autocast_context
from ..pytorch.precision import model_dtype

logger = logging.getLogger(__name__)


def warmup_compiled_training(encoder: nn.Module, config: RunConfig):
    """正式计时前预热真实 encoder 的前后向，不读取数据或改写参数梯度。"""
    if config.model.full_attention_residuals and config.model.transformer_activation != "swiglu":
        return
    device = next(encoder.parameters()).device
    started = time.perf_counter()
    batch_sizes = (config.batch_size, 1) if config.batch_size > 1 else (1,)
    # 避开容量与 FFN 隐藏宽度相等的偶然绑定；小尺寸提示会影响正式 batch 的选核。
    lengths = tuple(dict.fromkeys((max(2, config.model.context_capacity - 1), 1)))
    logger.info("CUDA 编译预热开始：串行复用当前模型，首次运行可能需要数分钟，完成后开始训练计时")
    graph = None
    with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
        for batch_size in batch_sizes:
            for length in lengths:
                shape_started = time.perf_counter()
                logger.info("编译预热：batch=%d tokens=%d，执行前向和反向", batch_size, length)
                tokens = torch.randn(
                    batch_size, length, config.model.d_model,
                    device=device, dtype=torch.float32, requires_grad=True,
                )
                with autocast_context(device, config.precision):
                    hidden = run_causal_encoder(encoder, {
                        "tokens": tokens,
                        "valid": torch.ones(batch_size, length, device=device, dtype=torch.bool),
                    }, current_only=True).hidden
                # 只请求输入梯度，触发所有局部 AOT 反向但不写入 parameter.grad。
                torch.autograd.grad(hidden.sum(), tokens)
                del hidden, tokens
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                logger.info(
                    "编译预热完成：batch=%d tokens=%d，耗时 %.1f 秒",
                    batch_size, length, time.perf_counter() - shape_started,
                )
        if (
            device.type == "cuda" and config.precision != "float32" and not config.runtime_debug.enabled
            and not config.activation_checkpoint_attention and not config.activation_checkpoint_ffn
            and not config.model.full_attention_residuals
        ):
            logger.info("CUDA 预热：捕获变长训练主干前向和反向图")
            graph = capture_training_graph(
                encoder, config.batch_size, config.model.context_capacity, model_dtype(config.precision),
                return_prefix=config.mtp.enabled,
            )
    logger.info("CUDA 编译预热完成，耗时 %.1f 秒", time.perf_counter() - started)
    return graph
