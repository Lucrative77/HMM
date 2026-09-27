from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image
from torch import nn
from transformers import AutoTokenizer, CLIPImageProcessor, CLIPModel

from data.frame_loader import SampledVideo

from .text_windows import build_token_windows, mean_pool_windows


class CLIPFusionEncoder(nn.Module):
    def __init__(
        self,
        model_path: str | Path,
        trainable: bool = True,
        gradient_checkpointing: bool = False,
        text_window_stride: int = 64,
    ) -> None:
        super().__init__()
        local_path = str(Path(model_path))
        self.model = CLIPModel.from_pretrained(local_path, local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(local_path, local_files_only=True)
        self.image_processor = CLIPImageProcessor.from_pretrained(
            local_path, local_files_only=True
        )
        if gradient_checkpointing and hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable()
        self.context_length = int(self.model.config.text_config.max_position_embeddings)
        special_tokens = int(self.tokenizer.num_special_tokens_to_add(pair=False))
        self.text_window_size = self.context_length - special_tokens
        self.text_window_stride = int(text_window_stride)
        if self.text_window_stride <= 0 or self.text_window_stride > self.text_window_size:
            raise ValueError(
                "CLIP文本窗口步长必须满足 "
                f"0 < stride <= {self.text_window_size}，实际为 {self.text_window_stride}"
            )
        self.text_window_aggregation = "mean"
        self.trainable = bool(trainable)
        self.output_dim = int(self.model.config.projection_dim)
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

        token_sequences = [
            self.tokenizer.encode(text, add_special_tokens=False, truncation=False)
            for text in texts
        ]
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
                encoded = self.tokenizer.pad(
                    {
                        "input_ids": [
                            self.tokenizer.build_inputs_with_special_tokens(
                                list(window.token_ids)
                            )
                            for window in batch_windows
                        ]
                    },
                    padding=True,
                    return_attention_mask=True,
                    return_tensors="pt",
                )
                encoded = {key: value.to(device) for key, value in encoded.items()}
                outputs.append(self.model.get_text_features(**encoded))
                owner_indices.extend(window.owner_index for window in batch_windows)
        return mean_pool_windows(torch.cat(outputs, dim=0), owner_indices, len(texts))

    def encode_images(self, images: Sequence[Image.Image], batch_size: int = 16) -> torch.Tensor:
        device = next(self.model.parameters()).device
        if not images:
            return torch.empty((0, self.output_dim), device=device)
        outputs: list[torch.Tensor] = []
        with self._context():
            for start in range(0, len(images), batch_size):
                batch = self.image_processor(
                    images=list(images[start : start + batch_size]),
                    return_tensors="pt",
                )["pixel_values"].to(device)
                outputs.append(self.model.get_image_features(pixel_values=batch))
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
                    batch = self.image_processor(
                        images=list(video.frames[start : start + frame_batch_size]),
                        return_tensors="pt",
                    )["pixel_values"].to(device)
                    frame_features.append(self.model.get_image_features(pixel_values=batch))
                pooled.append(torch.cat(frame_features, dim=0).mean(dim=0))
        return torch.stack(pooled, dim=0)
