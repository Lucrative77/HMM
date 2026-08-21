from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torch import nn


def _device(module: nn.Module) -> torch.device:
    return next(module.parameters()).device


def _text_vector(text: str, width: int = 256) -> torch.Tensor:
    values = torch.zeros(width)
    encoded = text.encode("utf-8")
    for value in encoded:
        values[value % width] += 1.0
    return values / max(1, len(encoded))


def _image_vector(image: Image.Image, size: int = 16) -> torch.Tensor:
    array = np.asarray(image.convert("RGB").resize((size, size)), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).reshape(-1)


class MockTextEncoder(nn.Module):
    def __init__(self, output_dim: int = 32) -> None:
        super().__init__()
        self.output_dim = output_dim
        self.network = nn.Sequential(nn.Linear(256, 64), nn.GELU(), nn.Linear(64, output_dim))

    @property
    def device(self) -> torch.device:
        return _device(self)

    def forward(self, texts: Sequence[str]) -> torch.Tensor:
        if not texts:
            return torch.empty((0, self.output_dim), device=self.device)
        return self.network(torch.stack([_text_vector(text) for text in texts]).to(self.device))


class MockImageEncoder(nn.Module):
    def __init__(self, output_dim: int = 32) -> None:
        super().__init__()
        self.output_dim = output_dim
        self.network = nn.Sequential(nn.Linear(3 * 16 * 16, 64), nn.GELU(), nn.Linear(64, output_dim))

    @property
    def device(self) -> torch.device:
        return _device(self)

    def forward(self, images: Sequence[Image.Image]) -> torch.Tensor:
        if not images:
            return torch.empty((0, self.output_dim), device=self.device)
        return self.network(torch.stack([_image_vector(image) for image in images]).to(self.device))


class MockVideoEncoder(nn.Module):
    def __init__(self, output_dim: int = 32, num_frames: int = 4) -> None:
        super().__init__()
        self.output_dim = output_dim
        self.num_frames = num_frames
        self.frame_encoder = MockImageEncoder(output_dim)
        self.temporal = nn.Sequential(nn.Linear(output_dim, output_dim), nn.GELU())

    @property
    def device(self) -> torch.device:
        return _device(self)

    def forward(self, videos: Sequence[Sequence[Image.Image]]) -> torch.Tensor:
        if not videos:
            return torch.empty((0, self.output_dim), device=self.device)
        return torch.stack([self.temporal(self.frame_encoder(frames).mean(dim=0)) for frames in videos])


class MockClipBranch(nn.Module):
    def __init__(self, output_dim: int = 32) -> None:
        super().__init__()
        self.output_dim = output_dim
        self.text_encoder = MockTextEncoder(output_dim)
        self.image_encoder = MockImageEncoder(output_dim)

    @property
    def device(self) -> torch.device:
        return _device(self)

    def encode_text(self, texts: Sequence[str]) -> torch.Tensor:
        return self.text_encoder(texts)

    def encode_images(self, images: Sequence[Image.Image]) -> torch.Tensor:
        return self.image_encoder(images)

    def encode_videos(self, videos: Sequence[Sequence[Image.Image]]) -> torch.Tensor:
        if not videos:
            return torch.empty((0, self.output_dim), device=self.device)
        return torch.stack([self.encode_images(frames).mean(dim=0) for frames in videos])