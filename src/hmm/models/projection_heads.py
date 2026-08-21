from __future__ import annotations

import torch
import torch.nn.functional as functional
from torch import nn


class SafeBatchNorm1d(nn.BatchNorm1d):
    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if self.training and value.ndim == 2 and value.shape[0] <= 1:
            return functional.batch_norm(
                value,
                self.running_mean,
                self.running_var,
                self.weight,
                self.bias,
                False,
                self.momentum,
                self.eps,
            )
        return super().forward(value)


class ProjectionHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            SafeBatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            SafeBatchNorm1d(output_dim),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.network(value)


def pad_or_truncate(value: torch.Tensor, target_dim: int) -> torch.Tensor:
    current = value.shape[-1]
    if current == target_dim:
        return value
    if current > target_dim:
        return value[..., :target_dim]
    return functional.pad(value, (0, target_dim - current))


class RunningZScore(nn.Module):
    def __init__(self, eps: float = 1.0e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.register_buffer("running_count", torch.tensor(0.0, dtype=torch.float64))
        self.register_buffer("running_mean", torch.tensor(0.0, dtype=torch.float64))
        self.register_buffer("running_m2", torch.tensor(0.0, dtype=torch.float64))

    @torch.no_grad()
    def _update(self, valid: torch.Tensor) -> None:
        values = valid.detach().double()
        count = torch.tensor(float(values.numel()), device=self.running_count.device, dtype=torch.float64)
        if count.item() == 0:
            return
        mean = values.mean().to(self.running_mean.device)
        m2 = ((values - mean.to(values.device)) ** 2).sum().to(self.running_m2.device)
        if self.running_count.item() == 0:
            self.running_count.copy_(count)
            self.running_mean.copy_(mean)
            self.running_m2.copy_(m2)
            return
        delta = mean - self.running_mean
        total = self.running_count + count
        self.running_mean.add_(delta * count / total)
        self.running_m2.add_(m2 + delta.square() * self.running_count * count / total)
        self.running_count.copy_(total)

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask = mask.bool()
        result = torch.zeros_like(values)
        valid = values[mask]
        if valid.numel() == 0:
            return result
        if self.training:
            mean = valid.mean()
            std = valid.std(unbiased=False)
            self._update(valid)
        else:
            if self.running_count.item() <= 0:
                raise RuntimeError("RunningZScore 尚未积累训练统计量")
            mean = self.running_mean.to(values.dtype).to(values.device)
            variance = self.running_m2 / self.running_count.clamp_min(1.0)
            std = variance.sqrt().to(values.dtype).to(values.device)
        result[mask] = (valid - mean) / (std + self.eps)
        return result