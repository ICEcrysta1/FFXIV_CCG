"""变长批次的 CUDA Graph 前反向捕获与重放。"""

import torch


def capture_packed_graph(module, *, width: int):
    """按有效 token 总数捕获 BC 前反向。每批必须在下一次重放前完成反向。"""
    device = next(module.parameters()).device
    batch_size, capacity, dtype = module.batch_size, module.capacity, module.dtype
    names, parameters = zip(*module.named_parameters(), strict=True)

    def run(tokens, positions, cu, readout, *weights):
        return torch.func.functional_call(
            module, dict(zip(names, weights, strict=True)), (tokens, positions, cu, readout),
        )

    graphs = {}
    # 每批只选一张图，完成反向再进入下一批，最大档先捕获，后续复用临时显存。
    pool = torch.cuda.graph_pool_handle()
    # 每个窗口有一个末状态，历史决策至少占一对状态和动作 token。
    padding_rows = torch.arange(batch_size * (capacity + 1) // 2, device=device, dtype=torch.int32)
    bins = (2, 6, 12, 20, 24, 26, *range(28, 41, 2), 42, 44, 48, 52, 56, 60, 62, 64)
    for length in sorted({capacity * n // 64 for n in bins}, reverse=True):
        if not length or torch.cuda.mem_get_info(device)[0] < torch.cuda.max_memory_allocated(device):
            break
        size = length * batch_size
        tokens = torch.randn(1, size, width, device=device, requires_grad=True)
        positions = torch.arange(size, device=device).remainder(length).unsqueeze(0)
        cu = torch.arange(batch_size + 1, device=device, dtype=torch.int32) * length
        readout = padding_rows[:(size + batch_size) // 2].clone()
        # 共享权重存储，捕获流只保留自己的梯度节点，训练流每步向原参数回传。
        views = tuple(p.detach().requires_grad_(p.requires_grad) for p in parameters)
        outputs = run(tokens, positions, cu, readout, *views)
        loss = sum(x.sum() for x in outputs) if module.return_prefix else outputs.sum()
        torch.autograd.grad(loss, (tokens, *views))
        del outputs, loss
        graphs[size] = torch.cuda.make_graphed_callables(
            run, (tokens, positions, cu, readout, *views), num_warmup_iters=0, pool=pool,
        )

    def replay(tokens, positions, cu, readout):
        windows = cu.numel() - 1
        decisions = readout.numel()
        if windows > batch_size or torch.get_autocast_dtype("cuda") != dtype:
            return None
        for size, graph in reversed(graphs.items()):
            padding = size - tokens.shape[1]
            slots = (size + batch_size) // 2
            if padding >= batch_size - windows and decisions <= slots:
                if windows < batch_size:
                    # 尾批的空窗口各自占用一条独立的单 token 序列。
                    ends = torch.arange(tokens.shape[1] + 1, tokens.shape[1] + batch_size - windows + 1,
                                        device=cu.device, dtype=cu.dtype)
                    cu = torch.cat((cu, ends))
                if decisions < slots:
                    # 分散补位，避免反向时所有无效读出同时向同一行累加零梯度。
                    readout = torch.cat((readout, padding_rows[decisions:slots]))
                output = graph(
                    torch.nn.functional.pad(tokens, (0, 0, 0, padding)),
                    torch.nn.functional.pad(positions, (0, padding)), cu, readout, *parameters,
                )
                if module.return_prefix:
                    hidden, key, value = output
                    count = tokens.shape[1]
                    return hidden[:decisions], key[:, :, :count], value[:, :, :count]
                return output[:decisions]
        return None

    return replay
