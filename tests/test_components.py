import torch

from hmm.losses.bpr import bpr_loss
from hmm.models.domain_discriminator import gradient_reverse
from hmm.models.graph_encoder import LocalGraphAttention
from hmm.models.modality_attention import ModalityAttention
from hmm.models.projection_heads import ProjectionHead, pad_or_truncate


def test_projection_and_padding_shapes():
    head = ProjectionHead(7, 9, 5, 0.0)
    head.eval()
    assert head(torch.randn(3, 7)).shape == (3, 5)
    assert pad_or_truncate(torch.ones(2, 3), 5).shape == (2, 5)
    assert pad_or_truncate(torch.ones(2, 7), 5).shape == (2, 5)


def test_attention_range_and_missing_mask():
    attention = ModalityAttention()
    features = torch.randn(4, 5, 8)
    mask = torch.tensor([[1, 1, 0, 1, 0]] * 4, dtype=torch.bool)
    representations, weights = attention(features, mask)
    assert representations.shape == (4, 8)
    assert torch.all((weights >= 0) & (weights <= 1))
    assert torch.all(weights[:, 2] == 0)
    assert torch.all(weights[:, 4] == 0)


def test_gat_without_neighbors_returns_center():
    gat = LocalGraphAttention(6)
    center = torch.randn(6)
    result, weights = gat(center, torch.empty(0, 6))
    assert torch.equal(result, center)
    assert weights.tolist() == [1.0]


def test_bpr_prefers_larger_positive_margin():
    good = bpr_loss(torch.tensor([3.0]), torch.tensor([1.0]))
    bad = bpr_loss(torch.tensor([1.0]), torch.tensor([3.0]))
    assert good < bad


def test_gradient_reversal_changes_gradient_direction():
    value = torch.tensor([2.0], requires_grad=True)
    gradient_reverse(value, 0.5).sum().backward()
    assert torch.allclose(value.grad, torch.tensor([-0.5]))