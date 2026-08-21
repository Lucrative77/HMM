from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch


@dataclass(frozen=True)
class TokenWindow:
    owner_index: int
    token_ids: tuple[int, ...]


def build_token_windows(
    token_sequences: Sequence[Sequence[int]],
    window_size: int,
    stride: int,
) -> list[TokenWindow]:
    if window_size <= 0:
        raise ValueError("文本窗口大小必须大于0")
    if stride <= 0 or stride > window_size:
        raise ValueError("文本窗口步长必须满足 0 < stride <= window_size")

    windows: list[TokenWindow] = []
    for owner_index, sequence in enumerate(token_sequences):
        token_ids = tuple(int(token_id) for token_id in sequence)
        if not token_ids:
            windows.append(TokenWindow(owner_index, ()))
            continue
        for start in range(0, len(token_ids), stride):
            window = token_ids[start : start + window_size]
            if not window:
                break
            windows.append(TokenWindow(owner_index, window))
            if start + window_size >= len(token_ids):
                break
    return windows


def mean_pool_windows(
    window_features: torch.Tensor,
    owner_indices: Sequence[int],
    owner_count: int,
) -> torch.Tensor:
    if window_features.ndim != 2:
        raise ValueError("window_features 必须是二维张量")
    if window_features.shape[0] != len(owner_indices):
        raise ValueError("窗口特征数量与 owner_indices 不一致")
    if owner_count < 0:
        raise ValueError("owner_count 不能小于0")
    if owner_count == 0:
        return window_features.new_empty((0, window_features.shape[-1]))

    indices = torch.as_tensor(owner_indices, device=window_features.device, dtype=torch.long)
    pooled = window_features.new_zeros((owner_count, window_features.shape[-1])).index_add(
        0, indices, window_features
    )
    counts = window_features.new_zeros((owner_count, 1)).index_add(
        0,
        indices,
        window_features.new_ones((window_features.shape[0], 1)),
    )
    return pooled / counts.clamp_min(1.0)