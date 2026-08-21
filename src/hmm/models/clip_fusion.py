from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Sequence

import open_clip
import torch
from PIL import Image
from torch import nn

from hmm.data.frame_loader import SampledVideo

from .text_windows import build_token_windows, mean_pool_windows


class CLIPFusionEncoder(nn.Module):
    def __init__(
        self,
        architecture: str,
        checkpoint_path: str | Path,
        trainable: bool = True,
        gradient_checkpointing: bool = False,
        text_window_stride: int = 64,
    ) -> None:
        super().__init__()
        pretrained_config = open_clip.get_pretrained_cfg(architecture, "openai") or {}
        model, _, preprocess = open_clip.create_model_and_transforms(
            architecture,
            pretrained=None,
            force_quick_gelu=bool(pretrained_config.get("quick_gelu", False)),
            image_mean=pretrained_config.get("mean"),
            image_std=pretrained_config.get("std"),
            image_interpolation=pretrained_config.get("interpolation"),
            image_resize_mode=pretrained_config.get("resize_mode"),
            pretrained_hf=False,
        )
        open_clip.load_checkpoint(model, str(checkpoint_path))
        self.model = model
        if gradient_checkpointing and hasattr(self.model, "set_grad_checkpointing"):
            self.model.set_grad_checkpointing(True)
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(architecture)
        self.context_length = int(getattr(self.tokenizer, "context_length", 77))
        self.text_window_size = self.context_length - 2
        self.text_window_stride = int(text_window_stride)
        if self.text_window_stride <= 0 or self.text_window_stride > self.text_window_size:
            raise ValueError(
                "CLIP文本窗口步长必须满足 "
                f"0 < stride <= {self.text_window_size}，实际为 {self.text_window_stride}"
            )
        self.text_window_aggregation = "mean"
        self.trainable = bool(trainable)
        projection = getattr(model, "text_projection")
        self.output_dim = int(projection.shape[-1])
        for parameter in self.model.parameters():
            parameter.requires_grad = self.trainable

    def _context(self):
        if not self.trainable:
            self.model.eval()
            return torch.no_grad()
        return nullcontext()

    def encode_texts(self, texts: Sequence[str], batch_size: int = 16) -> torch.Tensor:
        device = next(self.model.parameters()).device
        if not texts:
            return torch.empty((0, self.output_dim), device=device)

        token_sequences = [self.tokenizer.encode(text) for text in texts]
        windows = build_token_windows(
            token_sequences,
            self.text_window_size,
            self.text_window_stride,
        )
        outputs: list[torch.Tensor] = []
        owner_indices: list[int] = []
        with self._context():
            for start in range(0, len(windows), batch_size):
                batch_windows = windows[start : start + batch_size]
                tokens = torch.zeros(
                    (len(batch_windows), self.context_length),
                    device=device,
                    dtype=torch.long,
                )
                for row, window in enumerate(batch_windows):
                    sequence = [self.tokenizer.sot_token_id, *window.token_ids, self.tokenizer.eot_token_id]
                    tokens[row, : len(sequence)] = torch.as_tensor(sequence, device=device)
                outputs.append(self.model.encode_text(tokens, normalize=False))
                owner_indices.extend(window.owner_index for window in batch_windows)
        return mean_pool_windows(torch.cat(outputs, dim=0), owner_indices, len(texts))

    def encode_images(self, images: Sequence[Image.Image], batch_size: int = 16) -> torch.Tensor:
        device = next(self.model.parameters()).device
        if not images:
            return torch.empty((0, self.output_dim), device=device)
        outputs: list[torch.Tensor] = []
        with self._context():
            for start in range(0, len(images), batch_size):
                batch = torch.stack([self.preprocess(image) for image in images[start : start + batch_size]]).to(device)
                outputs.append(self.model.encode_image(batch, normalize=False))
        return torch.cat(outputs, dim=0)

    def encode_videos(self, videos: Sequence[SampledVideo], frame_batch_size: int = 32) -> torch.Tensor:
        device = next(self.model.parameters()).device
        if not videos:
            return torch.empty((0, self.output_dim), device=device)
        pooled: list[torch.Tensor] = []
        with self._context():
            for video in videos:
                frame_features: list[torch.Tensor] = []
                for start in range(0, len(video.frames), frame_batch_size):
                    batch = torch.stack(
                        [self.preprocess(frame) for frame in video.frames[start : start + frame_batch_size]]
                    ).to(device)
                    frame_features.append(self.model.encode_image(batch, normalize=False))
                pooled.append(torch.cat(frame_features, dim=0).mean(dim=0))
        return torch.stack(pooled, dim=0)