"""非门控前馈层直接使用 PyTorch 的原生激活函数。"""

import torch.nn.functional as F


def resolve_activation(name: str):
    if name == "relu":
        return F.relu
    if name == "gelu":
        return F.gelu
    raise ValueError("activation must be gelu, relu or swiglu")
