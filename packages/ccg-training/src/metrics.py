"""训练指标的设备端加权累积与集中读取。"""

from collections.abc import Mapping, Sequence

from ccg_kernels.pytorch.backend import torch


class MetricAccumulator:
    """只保留脱离计算图的定长累计值，汇报时一次搬回 CPU。"""

    def __init__(self, names: Sequence[str], *, device):
        self.names = tuple(names)
        self.display_names = self.names
        # 与原来的 Python float 累加精度一致，避免长 epoch 的低精度累计误差。
        self.totals = torch.zeros(len(self.names), dtype=torch.float64, device=device)
        self.weight = 0
        self.count_names: tuple[str, ...] = ()
        self.counts: torch.Tensor | None = None

    def update(
        self,
        metrics: Mapping[str, torch.Tensor],
        *,
        weight: int = 1,
        counts: Mapping[str, torch.Tensor] | None = None,
    ) -> None:
        values = torch.stack([metrics[name].detach() for name in self.names]).to(
            dtype=torch.float64,
        )
        self.totals.add_(values, alpha=weight)
        self.weight += weight
        if counts:
            # 按各指标的分子和分母累加，不再乘整批样本数。
            if self.counts is None:
                self.count_names = tuple(counts)
                self.counts = self.totals.new_zeros((len(counts), 2))
            self.counts.add_(torch.stack([counts[name].detach() for name in self.count_names]))

    def mean(self) -> dict[str, float]:
        values = self.totals if self.counts is None else torch.cat((self.totals, self.counts.flatten()))
        totals = iter(values.cpu().tolist())
        metrics = {name: next(totals) / max(1, self.weight) for name in self.names}
        for name in self.count_names:
            total, valid = next(totals), next(totals)
            if valid:
                metrics[name] = total / valid
        return metrics


__all__ = ["MetricAccumulator"]
