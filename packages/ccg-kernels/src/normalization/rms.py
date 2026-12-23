"""密集和压紧输入共用的无参数 token 归一化。"""

import torch
import torch.nn.functional as F


def normalize_tokens(tokens: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(tokens, (tokens.shape[-1],), eps=1e-5)
