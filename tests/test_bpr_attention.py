from __future__ import annotations

import torch

from hmm.losses.bpr import bpr_loss
from hmm.models.graph_encoder import LocalGraphAttention


def test_bpr_prefers_larger_positive_margin() -> None:
    good = bpr_loss(torch.tensor([3.0]), torch.tensor([0.0]))
    bad = bpr_loss(torch.tensor([0.0]), torch.tensor([3.0]))
    assert good < bad


def test_bpr_with_multiple_negatives_averages_over_k() -> None:
    # 1 正 vs 2 负：均值等价于分别计算两个 BPR 后取平均
    single1 = bpr_loss(torch.tensor([1.0]), torch.tensor([-1.0]))
    single2 = bpr_loss(torch.tensor([1.0]), torch.tensor([2.0]))
    multi = bpr_loss(torch.tensor([1.0]), torch.tensor([[-1.0, 2.0]]))
    assert torch.allclose(multi, (single1 + single2) / 2)


def test_bpr_with_more_negatives_is_harder() -> None:
    # 增加一个分数接近正例的负例，损失应变大
    easy = bpr_loss(torch.tensor([1.0]), torch.tensor([[-5.0]]))
    hard = bpr_loss(torch.tensor([1.0]), torch.tensor([[-5.0, 0.9]]))
    assert hard > easy


def test_local_gat_without_neighbors_returns_center() -> None:
    gat = LocalGraphAttention(4)
    center = torch.randn(4)
    output, weights = gat(center, torch.empty(0, 4))
    assert torch.equal(output, center)
    assert weights.tolist() == [1.0]


def test_local_gat_weights_form_distribution() -> None:
    gat = LocalGraphAttention(4)
    output, weights = gat(torch.randn(4), torch.randn(3, 4))
    assert output.shape == (4,)
    assert torch.all(weights >= 0)
    assert torch.allclose(weights.sum(), torch.tensor(1.0))