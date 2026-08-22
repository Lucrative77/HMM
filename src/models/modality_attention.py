from __future__ import annotations

import torch
from torch import nn


class ModalityAttention(nn.Module):
    def __init__(self, modality_count: int = 5) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(modality_count, modality_count),
            nn.GELU(),
            nn.Linear(modality_count, modality_count),
            nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor, modality_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if features.ndim != 3 or features.shape[1] != 5:
            raise ValueError("features 必须为 [tuple_count, 5, fusion_dim]")
        if modality_mask.shape != features.shape[:2]:
            raise ValueError("modality_mask 形状必须为 [tuple_count, 5]")
        pooled = features.mean(dim=-1)
        weights = self.network(pooled) * modality_mask.to(features.dtype)
        fused = (weights.unsqueeze(-1) * features).sum(dim=1)
        return fused, weights