from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
from typing import Sequence

import open_clip
import torch
from PIL import Image
from torch import nn
from transformers import AutoModel, AutoTokenizer

from hmm.data.frame_loader import SampledVideo

from .text_windows import build_token_windows, mean_pool_windows


class MCLIPTextTower(nn.Module):
    """M-CLIP 文本塔：XLM-RoBERTa-Large 编码器 + 官方 LinearTransformation。

    权重来源：
    - transformer：本地缓存/目录的 xlm-roberta-large；
    - LinearTransformation：M-CLIP 仓库 pytorch_model.bin 中的线性映射层。
    池化：对窗口内 token 隐藏状态按 attention mask 做加权平均，再经过线性映射。
    """

    def __init__(
        self,
        mclip_dir: str | Path,
        xlmr_large_dir: str | Path,
        trainable: bool = True,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(str(mclip_dir), local_files_only=True)
        self.transformer = AutoModel.from_pretrained(str(xlmr_large_dir), local_files_only=True)
        config = json.loads((Path(mclip_dir) / "config.json").read_text(encoding="utf-8"))
        transformer_dim = int(config.get("transformerDimensions", 1024))
        self.output_dim = int(config.get("numDims", 512))
        self.projection = nn.Linear(transformer_dim, self.output_dim)
        state = torch.load(Path(mclip_dir) / "pytorch_model.bin", map_location="cpu", weights_only=False)
        transformer_state = {
            key[len("transformer."):]: value
            for key, value in state.items()
            if key.startswith("transformer.")
        }
        projection_state = {
            key[len("LinearTransformation."):]: value
            for key, value in state.items()
            if key.startswith("LinearTransformation.")
        }
        if not transformer_state:
            raise ValueError(f"M-CLIP 检查点缺少 transformer 权重: {mclip_dir}")
        if not projection_state:
            raise ValueError(f"M-CLIP 检查点缺少 LinearTransformation 权重: {mclip_dir}")
        self.transformer.load_state_dict(transformer_state, strict=False)
        self.projection.load_state_dict(projection_state)
        self.trainable = bool(trainable)
        for parameter in self.transformer.parameters():
            parameter.requires_grad = self.trainable
        for parameter in self.projection.parameters():
            parameter.requires_grad = self.trainable
        if gradient_checkpointing and hasattr(self.transformer, "gradient_checkpointing_enable"):
            self.transformer.gradient_checkpointing_enable()

    def encode_window_batch(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        hidden = self.transformer(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return self.projection(pooled)


class MCLIPFusionEncoder(nn.Module):
    """文本—视觉融合编码器（M-CLIP 版本）。

    文本塔：M-CLIP（XLM-RoBERTa-Large + 线性映射，与 OpenAI CLIP 视觉塔对齐训练）；
    视觉塔：同一检查点体系中匹配的 OpenAI CLIP 图像塔（本工程使用 ViT-B/32）。
    视频分支：逐帧编码后平均。
    """

    def __init__(
        self,
        text_tower: MCLIPTextTower,
        clip_architecture: str,
        clip_checkpoint_path: str | Path,
        trainable: bool = True,
        gradient_checkpointing: bool = False,
        text_window_stride: int = 384,
    ) -> None:
        super().__init__()
        self.text_tower = text_tower
        pretrained_config = open_clip.get_pretrained_cfg(clip_architecture, "openai") or {}
        clip_model, _, preprocess = open_clip.create_model_and_transforms(
            clip_architecture,
            pretrained=None,
            force_quick_gelu=bool(pretrained_config.get("quick_gelu", False)),
            image_mean=pretrained_config.get("mean"),
            image_std=pretrained_config.get("std"),
            image_interpolation=pretrained_config.get("interpolation"),
            image_resize_mode=pretrained_config.get("resize_mode"),
            pretrained_hf=False,
        )
        open_clip.load_checkpoint(clip_model, str(clip_checkpoint_path))
        self.clip_model = clip_model
        if gradient_checkpointing and hasattr(self.clip_model, "set_grad_checkpointing"):
            self.clip_model.set_grad_checkpointing(True)
        self.preprocess = preprocess
        self.context_length = 512
        self.text_window_size = self.context_length - 2
        self.text_window_stride = int(text_window_stride)
        if self.text_window_stride <= 0 or self.text_window_stride > self.text_window_size:
            raise ValueError(
                "M-CLIP 文本窗口步长必须满足 "
                f"0 < stride <= {self.text_window_size}，实际为 {self.text_window_stride}"
            )
        self.text_window_aggregation = "mean"
        self.trainable = bool(trainable)
        self.output_dim = int(self.text_tower.output_dim)
        for parameter in self.clip_model.parameters():
            parameter.requires_grad = self.trainable

    def _context(self):
        if not self.trainable:
            self.clip_model.eval()
            self.text_tower.transformer.eval()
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
                batch = torch.stack(
                    [self.preprocess(image) for image in images[start : start + batch_size]]
                ).to(device)
                outputs.append(self.clip_model.encode_image(batch, normalize=False))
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
                    batch = torch.stack(
                        [self.preprocess(frame) for frame in video.frames[start : start + frame_batch_size]]
                    ).to(device)
                    frame_features.append(self.clip_model.encode_image(batch, normalize=False))
                pooled.append(torch.cat(frame_features, dim=0).mean(dim=0))
        return torch.stack(pooled, dim=0)