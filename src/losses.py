from __future__ import annotations

import torch
import torch.nn.functional as F


def bpr_loss(positive_scores: torch.Tensor, negative_scores: torch.Tensor) -> torch.Tensor:
    """贝叶斯个性化排序（BPR）损失：L = -mean(ln(sigmoid(s_pos - s_neg)))。"""
    pos = positive_scores.unsqueeze(-1) if positive_scores.dim() == 1 else positive_scores
    neg = negative_scores.unsqueeze(-1) if negative_scores.dim() == 1 else negative_scores
    if pos.shape[0] != neg.shape[0]:
        raise ValueError(f"BPR 批量维度不匹配: pos={tuple(pos.shape)}, neg={tuple(neg.shape)}")
    return -F.logsigmoid(pos - neg).mean()


def domain_classification_loss(logits: torch.Tensor, platform_labels: torch.Tensor) -> torch.Tensor:
    """跨平台域对抗交叉熵损失。"""
    return F.cross_entropy(logits, platform_labels.long())
