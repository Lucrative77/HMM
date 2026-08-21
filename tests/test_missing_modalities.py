from __future__ import annotations

import torch

from hmm.models.modality_attention import ModalityAttention


def test_missing_modalities_are_zero_weighted() -> None:
    attention = ModalityAttention()
    features = torch.randn(4, 5, 8)
    mask = torch.tensor([[1, 0, 1, 0, 1]] * 4, dtype=torch.bool)
    fused, weights = attention(features, mask)
    assert fused.shape == (4, 8)
    assert torch.equal(weights[:, 1], torch.zeros(4))
    assert torch.equal(weights[:, 3], torch.zeros(4))


def test_attention_weights_are_sigmoid_range_not_softmax() -> None:
    attention = ModalityAttention()
    features = torch.randn(7, 5, 8)
    mask = torch.ones(7, 5, dtype=torch.bool)
    _, weights = attention(features, mask)
    assert torch.all((weights >= 0.0) & (weights <= 1.0))
    assert not torch.allclose(weights.sum(dim=1), torch.ones(7), atol=1.0e-4)