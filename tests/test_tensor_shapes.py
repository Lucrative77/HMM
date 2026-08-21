from __future__ import annotations

import torch

from hmm.data.frame_loader import deterministic_tuple_indices, tuple_count
from hmm.models.projection_heads import ProjectionHead, RunningZScore, pad_or_truncate


def test_projection_feature_dimensions() -> None:
    head = ProjectionHead(7, 11, 5, 0.0)
    head.eval()
    output = head(torch.randn(3, 7))
    assert output.shape == (3, 5)
    assert pad_or_truncate(output, 8).shape == (3, 8)
    assert pad_or_truncate(output, 3).shape == (3, 3)


def test_cartesian_tuple_count_and_sampling() -> None:
    assert tuple_count(2, 3, 4) == 24
    assert tuple_count(0, 3, 4) == 12
    first = deterministic_tuple_indices(100, 9, 42, "actor")
    second = deterministic_tuple_indices(100, 9, 42, "actor")
    assert len(first) == 9
    assert first == second


def test_running_zscore_uses_mask_and_running_statistics() -> None:
    normalizer = RunningZScore()
    values = torch.tensor([1.0, 2.0, 100.0])
    mask = torch.tensor([True, True, False])
    trained = normalizer(values, mask)
    assert trained[2].item() == 0.0
    normalizer.eval()
    evaluated = normalizer(torch.tensor([1.0, 2.0]), torch.tensor([True, True]))
    assert torch.isfinite(evaluated).all()