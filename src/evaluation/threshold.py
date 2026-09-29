from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .binary_metrics import BinaryMetrics, compute_binary_metrics

THRESHOLD_CRITERIA = ("max_f1_then_accuracy", "max_accuracy", "youden_j")


@dataclass(frozen=True)
class ThresholdSelection:
    threshold: float
    metrics: BinaryMetrics
    selection_split: str = "validation"
    criterion: str = "max_f1_then_accuracy"


RankingFn = Callable[[BinaryMetrics, float], tuple[float, ...]]


def _select_by_ranking(
    truth: np.ndarray,
    values: np.ndarray,
    candidates: Sequence[float],
    ranking: RankingFn,
) -> tuple[float, BinaryMetrics]:
    best: tuple[tuple[float, ...], float, BinaryMetrics] | None = None
    for threshold in candidates:
        metrics = compute_binary_metrics(truth, values, float(threshold))
        key = ranking(metrics, float(threshold))
        if best is None or key > best[0]:
            best = (key, float(threshold), metrics)
    assert best is not None
    return best[1], best[2]


def select_validation_threshold(
    labels: Sequence[int],
    scores: Sequence[float],
    criterion: str = "max_f1_then_accuracy",
) -> ThresholdSelection:
    if criterion not in THRESHOLD_CRITERIA:
        raise ValueError(f"未知阈值准则 {criterion!r}，可选: {THRESHOLD_CRITERIA}")
    values = np.asarray(scores, dtype=np.float64)
    truth = np.asarray(labels, dtype=np.int64)
    if values.size == 0:
        raise ValueError("验证集不能为空")
    if values.shape != truth.shape:
        raise ValueError("验证集标签与分数形状不一致")
    candidates = list(np.unique(values))
    candidates.append(float(np.nextafter(values.max(), np.inf)))

    if criterion == "max_f1_then_accuracy":
        def ranking(m: BinaryMetrics, t: float) -> tuple[float, float, float]:
            return (m.f1, m.accuracy, t)
    elif criterion == "max_accuracy":
        def ranking(m: BinaryMetrics, t: float) -> tuple[float, float, float]:
            return (m.accuracy, m.f1, t)
    else:  # youden_j: 最大化 sensitivity + specificity - 1，平衡召回与特异度
        n_positive = float(np.count_nonzero(truth == 1))
        n_negative = float(truth.size - n_positive)

        def ranking(m: BinaryMetrics, t: float) -> tuple[float, float, float]:
            specificity = m.tn / n_negative if n_negative > 0 else 1.0
            return (m.recall + specificity - 1.0, m.accuracy, t)

    threshold, metrics = _select_by_ranking(truth, values, candidates, ranking)
    return ThresholdSelection(threshold=threshold, metrics=metrics, criterion=criterion)
