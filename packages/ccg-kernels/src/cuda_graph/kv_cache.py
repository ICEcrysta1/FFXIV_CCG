"""回放时捕获连续决策的固定形状前向。"""

import torch


class SuffixGraph:
    """每组合批轨迹共用一张图。容量固定，实际有效列由每行掩码决定。"""

    def __init__(self, forward, encoder, tokens, positions, cache, capacity):
        self.capacity = capacity
        self.tokens = torch.zeros_like(tokens)
        self.positions = torch.zeros_like(positions)
        self.visible = torch.zeros(
            (tokens.shape[0], capacity + tokens.shape[1]), dtype=torch.bool, device=tokens.device,
        )
        self.visible[:, -1] = True

        def buffers(layers):
            return tuple(x.new_zeros((*x.shape[:2], capacity, x.shape[-1])) for x in layers)

        self.keys = buffers(cache.key_cache)
        self.values = buffers(cache.value_cache)
        args = (encoder, self.tokens, self.positions, self.visible, self.keys, self.values)
        self.graph = torch.cuda.CUDAGraph()
        # 预热不保留 AMP 临时权重，图中转换直接读取当前模型参数。
        with torch.cuda.device(tokens.device), torch.autocast(
            "cuda", enabled=torch.is_autocast_enabled("cuda"),
            dtype=torch.get_autocast_dtype("cuda"), cache_enabled=False,
        ):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                forward(*args)
            with torch.cuda.graph(self.graph, stream=stream, capture_error_mode="thread_local"):
                self.hidden, self.new_keys, self.new_values = forward(*args)

    def replay(self, tokens, positions, visible, cache):
        batch, count = tokens.shape[:2]
        width = cache.prefix_valid.shape[1]
        self.tokens[:batch].copy_(tokens)
        self.positions[:batch].copy_(positions)
        self.visible.zero_()
        self.visible[:batch, :width].copy_(visible[:, :-count])
        self.visible[:batch, -count:].copy_(visible[:, -count:])
        for buffers, layers in ((self.keys, cache.key_cache), (self.values, cache.value_cache)):
            for target, layer in zip(buffers, layers, strict=True):
                target[:batch, :, :width].copy_(layer)
        self.graph.replay()
        # 逐层 K/V 会在本步立即压紧，只有当前表示需要独立于下次重放。
        return self.hidden[:batch].clone(), self.new_keys, self.new_values
