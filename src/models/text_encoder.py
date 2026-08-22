from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Sequence

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from .text_windows import build_token_windows, mean_pool_windows


class TextEncoder(nn.Module):
    def __init__(
        self,
        model_path: str | Path,
        max_length: int = 512,
        window_stride: int = 384,
        trainable: bool = True,
        gradient_checkpointing: bool = False,
        pooling: str = "pooler_then_cls",
    ) -> None:
        super().__init__()
        self.model_path = str(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)
        self.model = AutoModel.from_pretrained(self.model_path, local_files_only=True)
        self.max_length = int(max_length)
        special_tokens = int(self.tokenizer.num_special_tokens_to_add(pair=False))
        self.window_size = self.max_length - special_tokens
        self.window_stride = int(window_stride)
        if self.window_stride <= 0 or self.window_stride > self.window_size:
            raise ValueError(
                f"BERT文本窗口步长必须满足 0 < stride <= {self.window_size}，实际为 {self.window_stride}"
            )
        self.window_aggregation = "mean"
        self.pooling = str(pooling)
        if self.pooling not in ("pooler_then_cls", "cls"):
            raise ValueError(
                f"不支持的文本池化方式: {self.pooling}（可选 pooler_then_cls / cls）"
            )
        self.trainable = bool(trainable)
        self.output_dim = int(self.model.config.hidden_size)
        self.pooling_used = "pooler_output"
        if gradient_checkpointing and hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable()
        for parameter in self.model.parameters():
            parameter.requires_grad = self.trainable

    def forward(self, texts: Sequence[str], batch_size: int = 16) -> torch.Tensor:
        device = next(self.model.parameters()).device
        if not texts:
            return torch.empty((0, self.output_dim), device=device)

        token_sequences = [
            self.tokenizer.encode(text, add_special_tokens=False, truncation=False) for text in texts
        ]
        windows = build_token_windows(token_sequences, self.window_size, self.window_stride)
        outputs: list[torch.Tensor] = []
        owner_indices: list[int] = []
        context = nullcontext() if self.trainable else torch.no_grad()
        if not self.trainable:
            self.model.eval()
        with context:
            for start in range(0, len(windows), batch_size):
                batch_windows = windows[start : start + batch_size]
                batch = self.tokenizer.pad(
                    {
                        "input_ids": [
                            self.tokenizer.build_inputs_with_special_tokens(list(window.token_ids))
                            for window in batch_windows
                        ]
                    },
                    padding=True,
                    return_tensors="pt",
                )
                batch = {key: value.to(device) for key, value in batch.items()}
                result = self.model(**batch)
                if self.pooling == "cls":
                    self.pooling_used = "last_hidden_state_cls"
                    pooled = result.last_hidden_state[:, 0]
                else:
                    pooled = getattr(result, "pooler_output", None)
                    if pooled is None:
                        self.pooling_used = "last_hidden_state_cls"
                        pooled = result.last_hidden_state[:, 0]
                outputs.append(pooled)
                owner_indices.extend(window.owner_index for window in batch_windows)

        return mean_pool_windows(torch.cat(outputs, dim=0), owner_indices, len(texts))
