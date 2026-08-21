from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image
from torch import nn
from torchvision.models import ResNet101_Weights, resnet101


class ImageEncoder(nn.Module):
    def __init__(self, weights_path: str | Path, trainable: bool = True) -> None:
        super().__init__()
        backbone = resnet101(weights=None)
        state_dict = torch.load(Path(weights_path), map_location="cpu", weights_only=True)
        backbone.load_state_dict(state_dict)
        self.output_dim = int(backbone.fc.in_features)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.preprocess = ResNet101_Weights.IMAGENET1K_V2.transforms()
        self.trainable = bool(trainable)
        for parameter in self.backbone.parameters():
            parameter.requires_grad = self.trainable

    def forward(self, images: Sequence[Image.Image], batch_size: int = 16) -> torch.Tensor:
        device = next(self.backbone.parameters()).device
        if not images:
            return torch.empty((0, self.output_dim), device=device)
        outputs: list[torch.Tensor] = []
        context = nullcontext() if self.trainable else torch.no_grad()
        if not self.trainable:
            self.backbone.eval()
        with context:
            for start in range(0, len(images), batch_size):
                batch = torch.stack([self.preprocess(image) for image in images[start : start + batch_size]]).to(device)
                outputs.append(self.backbone(batch))
        return torch.cat(outputs, dim=0)