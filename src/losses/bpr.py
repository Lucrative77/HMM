from __future__ import annotations

import torch
import torch.nn.functional as functional


def bpr_loss(positive_scores: torch.Tensor, negative_scores: torch.Tensor) -> torch.Tensor:
    """BPR 排序损失。

    支持两种输入：
    - negative_scores 形状 [B]，单个负例，等价于经典 BPR。
    - negative_scores 形状 [B, K]，每个正对配 K 个负例，对所有负例取平均，
      梯度同时作用于每个负例，避免只依赖单个随机负例导致信号过弱。
    """
    positive = positive_scores
    negative = negative_scores
    if negative.dim() == 1:
        negative = negative.unsqueeze(-1)
    if positive.dim() != 1 or positive.shape[0] != negative.shape[0]:
        raise ValueError(
            f"BPR 形状不匹配: positive={tuple(positive.shape)} negative={tuple(negative.shape)}"
        )
    return -functional.logsigmoid(positive.unsqueeze(-1) - negative).mean()