from __future__ import annotations

import torch
import torch.nn.functional as functional


def domain_classification_loss(logits: torch.Tensor, platform_labels: torch.Tensor) -> torch.Tensor:
    return functional.cross_entropy(logits, platform_labels.long())