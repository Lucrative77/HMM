from __future__ import annotations

import random

import numpy as np
import torch

from hmm.evaluation.binary_metrics import compute_binary_metrics
from hmm.evaluation.threshold import select_validation_threshold
from hmm.reproducibility import seed_everything


def test_validation_threshold_maximizes_f1() -> None:
    selection = select_validation_threshold([0, 0, 1, 1], [-2.0, -1.0, 0.2, 0.8])
    assert selection.threshold == 0.2
    assert selection.metrics.f1 == 1.0
    assert selection.metrics.accuracy == 1.0


def test_binary_metrics_and_confusion_counts() -> None:
    metrics = compute_binary_metrics([1, 1, 0, 0], [2.0, -1.0, 1.0, -2.0], 0.0)
    assert metrics.tp == metrics.tn == metrics.fp == metrics.fn == 1
    assert metrics.accuracy == 0.5
    assert metrics.precision == 0.5
    assert metrics.recall == 0.5
    assert metrics.f1 == 0.5


def test_zero_division_is_zero() -> None:
    metrics = compute_binary_metrics([1, 0], [-2.0, -1.0], 0.0)
    assert metrics.precision == 0.0
    assert metrics.recall == 0.0
    assert metrics.f1 == 0.0


def test_seed_reproducibility() -> None:
    seed_everything(42)
    first = (random.random(), np.random.rand(), torch.rand(2))
    seed_everything(42)
    second = (random.random(), np.random.rand(), torch.rand(2))
    assert first[0] == second[0]
    assert first[1] == second[1]
    assert torch.equal(first[2], second[2])