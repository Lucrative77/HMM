from __future__ import annotations

import torch
from torch import nn
from torch.autograd import Function


class _GradientReversal(Function):
    @staticmethod
    def forward(ctx, value: torch.Tensor, coefficient: float) -> torch.Tensor:
        ctx.coefficient = coefficient
        return value.view_as(value)

    @staticmethod
    def backward(ctx, gradient: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.coefficient * gradient, None


def gradient_reverse(value: torch.Tensor, coefficient: float = 1.0) -> torch.Tensor:
    return _GradientReversal.apply(value, float(coefficient))


class DomainDiscriminator(nn.Module):
    def __init__(self, dimension: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(dimension, dimension),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            nn.Linear(dimension, 2),
        )

    def forward(self, embeddings: torch.Tensor, grl_coefficient: float = 1.0) -> torch.Tensor:
        return self.network(gradient_reverse(embeddings, grl_coefficient))