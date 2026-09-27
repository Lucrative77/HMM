from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image
from torch import nn
from sentence_transformers import SentenceTransformer
from transformers import CLIPImageProcessor, CLIPModel

from data.frame_loader import SampledVideo

from .text_windows import build_token_windows, mean_pool_windows


class MCLIPTextTower(nn.Module):
    """Sentence-Transformers 多语言 CLIP 文本塔。

    当前模型由 multilingual DistilBERT、mean pooling 和 768→512 Dense 组成，
    整个流水线均从同一个本地 Sentence-Transformers 目录加载。
    """

    def __init__(
        self,
        mclip_dir: str | Path,
        max_length: int | None = None,
        trainable: bool = True,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.model = SentenceTransformer(
            str(Path(mclip_dir)), device="cpu", local_files_only=True
        )
        self.tokenizer = self.model.tokenizer
        model_limit = int(self.model.max_seq_length)
        self.context_length = model_limit if max_length is None else int(max_length)
        if self.context_length <= 0 or self.context_length > model_limit:
            raise ValueError(
                f"多语言 CLIP max_length 必须在 1..{model_limit}，实际为 {self.context_length}"
            )
        self.model.max_seq_length = self.context_length
        special_tokens = int(self.tokenizer.num_special_tokens_to_add(pair=False))
        self.text_window_size = self.context_length - special_tokens
        output_dim = self.model.get_sentence_embedding_dimension()
        if output_dim is None:
            raise ValueError(f"无法确定多语言 CLIP 文本维度: {mclip_dir}")
        self.output_dim = int(output_dim)
        self.trainable = bool(trainable)
        for parameter in self.model.parameters():
            parameter.requires_grad = self.trainable
        transformer = self.model[0].auto_model
        if gradient_checkpointing and hasattr(transformer, "gradient_checkpointing_enable"):
            transformer.gradient_checkpointing_enable()

    def encode_window_batch(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        features = self.model(
            {"input_ids": input_ids, "attention_mask": attention_mask}
        )
        return features["sentence_embedding"]


class MCLIPFusionEncoder(nn.Module):
    """文本—视觉融合编码器（M-CLIP 版本）。

    文本塔：Sentence-Transformers multilingual DistilBERT + Dense；
    视觉塔：与文本塔对齐的 OpenAI CLIP ViT-B/32。
    视频分支：逐帧编码后平均。
    """

    def __init__(
        self,
        text_tower: MCLIPTextTower,
        clip_model_path: str | Path,
        trainable: bool = True,
        gradient_checkpointing: bool = False,
        text_window_stride: int = 96,
    ) -> None:
        super().__init__()
        self.text_tower = text_tower
        local_path = str(Path(clip_model_path))
        self.clip_model = CLIPModel.from_pretrained(local_path, local_files_only=True)
        self.image_processor = CLIPImageProcessor.from_pretrained(
            local_path, local_files_only=True
        )
        if gradient_checkpointing and hasattr(self.clip_model, "gradient_checkpointing_enable"):
            self.clip_model.gradient_checkpointing_enable()
        self.context_length = self.text_tower.context_length
        self.text_window_size = self.text_tower.text_window_size
        self.text_window_stride = int(text_window_stride)
        if self.text_window_stride <= 0 or self.text_window_stride > self.text_window_size:
            raise ValueError(
                "M-CLIP 文本窗口步长必须满足 "
                f"0 < stride <= {self.text_window_size}，实际为 {self.text_window_stride}"
            )
        self.text_window_aggregation = "mean"
        self.trainable = bool(trainable)
        self.output_dim = int(self.text_tower.output_dim)
        visual_dim = int(self.clip_model.config.projection_dim)
        if visual_dim != self.output_dim:
            raise ValueError(
                f"多语言文本维度 {self.output_dim} 与 CLIP 视觉维度 {visual_dim} 不一致"
            )
        for parameter in self.clip_model.parameters():
            parameter.requires_grad = self.trainable

    def _context(self):
        if not self.trainable:
            self.clip_model.eval()
        if not self.text_tower.trainable:
            self.text_tower.model.eval()
        if not self.trainable and not self.text_tower.trainable:
            return torch.no_grad()
        return nullcontext()

    def encode_texts(self, texts: Sequence[str], batch_size: int = 8) -> torch.Tensor:
        device = next(self.parameters()).device
        if not texts:
            return torch.empty((0, self.output_dim), device=device)
        token_sequences = [
            self.text_tower.tokenizer.encode(text, add_special_tokens=False, truncation=False)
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
                encoded = self.text_tower.tokenizer.pad(
                    {
                        "input_ids": [
                            self.text_tower.tokenizer.build_inputs_with_special_tokens(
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
                outputs.append(self.text_tower.encode_window_batch(**encoded))
                owner_indices.extend(window.owner_index for window in batch_windows)
        return mean_pool_windows(torch.cat(outputs, dim=0), owner_indices, len(texts))

    def encode_images(self, images: Sequence[Image.Image], batch_size: int = 8) -> torch.Tensor:
        device = next(self.parameters()).device
        if not images:
            return torch.empty((0, self.output_dim), device=device)
        outputs: list[torch.Tensor] = []
        with self._context():
            for start in range(0, len(images), batch_size):
                batch = self.image_processor(
                    images=list(images[start : start + batch_size]),
                    return_tensors="pt",
                )["pixel_values"].to(device)
                outputs.append(self.clip_model.get_image_features(pixel_values=batch))
        return torch.cat(outputs, dim=0)

    def encode_videos(self, videos: Sequence[SampledVideo], frame_batch_size: int = 16) -> torch.Tensor:
        device = next(self.parameters()).device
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
                    frame_features.append(
                        self.clip_model.get_image_features(pixel_values=batch)
                    )
                pooled.append(torch.cat(frame_features, dim=0).mean(dim=0))
        return torch.stack(pooled, dim=0)
