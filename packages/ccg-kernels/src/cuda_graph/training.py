"""变长批次的 CUDA Graph 前反向捕获与重放。"""

import torch


def capture_packed_graph(module, *, width: int):
    """按有效 token 总数捕获 BC 前反向。每批必须在下一次重放前完成反向。"""
    device = next(module.parameters()).device
    batch_size, capacity, dtype = module.batch_size, module.capacity, module.dtype
    names, parameters = zip(*module.named_parameters(), strict=True)

    def run(tokens, positions, cu, *weights):
        return torch.func.functional_call(module, dict(zip(names, weights, strict=True)), (tokens, positions, cu))

    graphs = {}
    # 每批只选一张图，完成反向再进入下一批，最大档先捕获，后续复用临时显存。
    pool = torch.cuda.graph_pool_handle()
    # 半满附近按容量的 1/64 分档，尾批单独用小档，满长档重算门控以限制峰值。
    bins = (6, 12, 20, 24, 26, *range(28, 41), 42, 44, 48, 64)
    for length in sorted({capacity * n // 64 for n in bins}, reverse=True):
        if not length or torch.cuda.mem_get_info(device)[0] < torch.cuda.max_memory_allocated(device):
            break
        size = length * batch_size
        tokens = torch.randn(1, size, width, device=device, requires_grad=True)
        positions = torch.arange(size, device=device).remainder(length).unsqueeze(0)
        cu = torch.arange(batch_size + 1, device=device, dtype=torch.int32) * length
        # 共享权重存储，捕获流只保留自己的梯度节点，训练流每步向原参数回传。
        views = tuple(p.detach().requires_grad_(p.requires_grad) for p in parameters)
        outputs = run(tokens, positions, cu, *views)
        loss = sum(x.sum() for x in outputs) if module.return_prefix else outputs.sum()
        torch.autograd.grad(loss, (tokens, *views))
        del outputs, loss
        graphs[size] = torch.cuda.make_graphed_callables(
            run, (tokens, positions, cu, *views), num_warmup_iters=0, pool=pool,
        )

    def replay(tokens, positions, cu):
        actual = cu.numel() - 1
        if actual > batch_size or torch.get_autocast_dtype("cuda") != dtype:
            return None
        for size, graph in reversed(graphs.items()):
            padding = size - tokens.shape[1]
            if padding >= batch_size - actual:
                if actual < batch_size:
                    # 尾批每个空位补一条独立的单 token 序列，读出后丢弃。
                    ends = torch.arange(tokens.shape[1] + 1, tokens.shape[1] + batch_size - actual + 1,
                                        device=cu.device, dtype=cu.dtype)
                    cu = torch.cat((cu, ends))
                output = graph(
                    torch.nn.functional.pad(tokens, (0, 0, 0, padding)),
                    torch.nn.functional.pad(positions, (0, padding)), cu, *parameters,
                )
                if module.return_prefix:
                    hidden, key, value = output
                    count = tokens.shape[1]
                    return hidden[:actual], key[:, :, :count], value[:, :, :count]
                return output[:actual]
        return None

    return replay
