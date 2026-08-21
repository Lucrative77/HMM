from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Sequence

import torch
from torch import nn
from transformers import VivitImageProcessor, VivitModel

from hmm.data.frame_loader import SampledVideo, load_sampled_video


class VideoEncoder(nn.Module):
    def __init__(
        self,
        model_path: str | Path,
        trainable: bool = True,
        gradient_checkpointing: bool = False,
        pooling: str = "cls",
    ) -> None:
        super().__init__()
        self.model_path = str(model_path)
        self.processor = VivitImageProcessor.from_pretrained(self.model_path, local_files_only=True)
        self.model = VivitModel.from_pretrained(self.model_path, local_files_only=True)
        self.trainable = bool(trainable)
        self.output_dim = int(self.model.config.hidden_size)
        self.required_frames = int(getattr(self.model.config, "num_frames", 32))
        self.pooling = str(pooling)
        if self.pooling not in {"cls", "pooler_then_cls"}:
            raise ValueError(f"不支持的 ViViT pooling 策略: {self.pooling}")
        self.pooling_used = "last_hidden_state_cls" if self.pooling == "cls" else "pooler_output"
        if gradient_checkpointing and self.trainable and hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable()
        for parameter in self.model.parameters():
            parameter.requires_grad = self.trainable

    def load_videos(self, paths: Sequence[Path], padding: str) -> list[SampledVideo]:
        loaded: list[SampledVideo] = []
        for path in paths:
            video = load_sampled_video(path, self.required_frames, padding)
            if video is not None:
                loaded.append(video)
        return loaded

    def forward(self, videos: Sequence[SampledVideo], batch_size: int = 1) -> torch.Tensor:
        device = next(self.model.parameters()).device
        if not videos:
            return torch.empty((0, self.output_dim), device=device)
        outputs: list[torch.Tensor] = []
        context = nullcontext() if self.trainable else torch.no_grad()
        if not self.trainable:
            self.model.eval()
        with context:
            for start in range(0, len(videos), batch_size):
                pixel_values: list[torch.Tensor] = []
                for video in videos[start : start + batch_size]:
                    processed = self.processor(list(video.frames), return_tensors="pt")
                    value = processed["pixel_values"]
                    if value.ndim == 4:
                        value = value.unsqueeze(0)
                    pixel_values.append(value)
                batch = torch.cat(pixel_values, dim=0).to(device)
                result = self.model(pixel_values=batch)
                if self.pooling == "cls":
                    self.pooling_used = "last_hidden_state_cls"
                    pooled = result.last_hidden_state[:, 0]
                else:
                    pooled = getattr(result, "pooler_output", None)
                    if pooled is None:
                        self.pooling_used = "last_hidden_state_cls"
                        pooled = result.last_hidden_state[:, 0]
                outputs.append(pooled)
        return torch.cat(outputs, dim=0)