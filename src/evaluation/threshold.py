from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .binary_metrics import BinaryMetrics, compute_binary_metrics

THRESHOLD_CRITERIA = ("max_accuracy_then_f1",)


@dataclass(frozen=True)
class ThresholdSelection:
    threshold: float
    metrics: BinaryMetrics
    selection_split: str = "validation"
    criterion: str = "max_accuracy_then_f1"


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
    probabilities: Sequence[float],
    criterion: str = "max_accuracy_then_f1",
) -> ThresholdSelection:
    if criterion not in THRESHOLD_CRITERIA:
        raise ValueError(f"未知阈值准则 {criterion!r}，可选: {THRESHOLD_CRITERIA}")
    values = np.asarray(probabilities, dtype=np.float64)
    truth = np.asarray(labels, dtype=np.int64)
    if values.size == 0:
        raise ValueError("验证集不能为空")
    if values.shape != truth.shape:
        raise ValueError("验证集标签与分数形状不一致")
    if not np.isfinite(values).all():
        raise ValueError("验证集概率必须全部为有限数值")
    if np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("验证集概率必须位于 [0, 1]")
    if not np.isin(truth, (0, 1)).all():
        raise ValueError("验证集标签必须为 0 或 1")

    unique_probabilities = np.unique(values)
    midpoints = (
        (unique_probabilities[:-1] + unique_probabilities[1:]) / 2.0
        if unique_probabilities.size > 1
        else np.empty(0, dtype=np.float64)
    )
    candidates = np.unique(np.concatenate(([0.0], midpoints, [1.0]))).tolist()

    def ranking(m: BinaryMetrics, t: float) -> tuple[float, float, float, float]:
        return (m.accuracy, m.f1, -abs(t - 0.5), -t)

    threshold, metrics = _select_by_ranking(truth, values, candidates, ranking)
    return ThresholdSelection(threshold=threshold, metrics=metrics, criterion=criterion)
