import numpy as np

from hmm.evaluation.binary_metrics import BinaryMetrics, compute_binary_metrics
from hmm.evaluation.threshold import select_validation_threshold


def test_validation_threshold_maximizes_f1_then_accuracy():
    labels = [0, 0, 1, 1]
    scores = [0.1, 0.2, 0.8, 0.9]
    selected = select_validation_threshold(labels, scores)
    assert selected.threshold == 0.8
    assert selected.metrics.f1 == 1.0
    assert selected.metrics.accuracy == 1.0


def test_validation_threshold_tie_uses_larger_value(monkeypatch):
    constant = BinaryMetrics(0.5, 0.5, 0.5, 0.5, 1, 1, 1, 1)
    monkeypatch.setattr(
        "hmm.evaluation.threshold.compute_binary_metrics",
        lambda *_args, **_kwargs: constant,
    )
    selected = select_validation_threshold([0, 1], [0.1, 0.2])
    assert selected.metrics.f1 == 0.5
    assert selected.metrics.accuracy == 0.5
    assert selected.threshold == np.nextafter(0.2, np.inf)


def test_validation_threshold_max_accuracy_criterion() -> None:
    labels = [0, 0, 1, 1]
    scores = [0.1, 0.2, 0.8, 0.9]
    selected = select_validation_threshold(labels, scores, criterion="max_accuracy")
    assert selected.threshold == 0.8
    assert selected.metrics.f1 == 1.0
    assert selected.criterion == "max_accuracy"


def test_validation_threshold_youden_j_criterion() -> None:
    labels = [0, 0, 1, 1]
    scores = [0.1, 0.2, 0.8, 0.9]
    selected = select_validation_threshold(labels, scores, criterion="youden_j")
    assert selected.threshold == 0.8
    assert selected.metrics.f1 == 1.0
    assert selected.criterion == "youden_j"


def test_validation_threshold_rejects_unknown_criterion() -> None:
    try:
        select_validation_threshold([0, 1], [0.1, 0.2], criterion="not_a_criterion")
    except ValueError as exc:
        assert "not_a_criterion" in str(exc)
    else:
        raise AssertionError("未知准则应抛出 ValueError")


def test_binary_metrics_zero_division_and_confusion_counts():
    metrics = compute_binary_metrics([0, 1], [0.1, 0.2], threshold=1.0)
    assert metrics.precision == 0.0
    assert metrics.recall == 0.0
    assert metrics.f1 == 0.0
    assert (metrics.tn, metrics.fn) == (1, 1)