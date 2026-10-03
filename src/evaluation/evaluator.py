from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

from data.actor_dataset import ActorRepository
from data.pair_dataset import PairRecord
from models.hmm import HMMModel

from .binary_metrics import BinaryMetrics, compute_binary_metrics


@dataclass(frozen=True)
class EvaluationResult:
    labels: list[int]
    probabilities: list[float]
    predictions: list[int]
    metrics: BinaryMetrics


@torch.no_grad()
def encode_actor_cache(
    model: HMMModel,
    actors: ActorRepository,
    actor_ids: Sequence[str],
    batch_size: int,
) -> dict[str, torch.Tensor]:
    model.eval()
    cache: dict[str, torch.Tensor] = {}
    unique_ids = list(dict.fromkeys(actor_ids))
    for start in range(0, len(unique_ids), batch_size):
        batch_ids = unique_ids[start : start + batch_size]
        records = [actors[actor_id] for actor_id in batch_ids]
        embeddings, _, _ = model.encode_users(records)
        for actor_id, embedding in zip(batch_ids, embeddings, strict=True):
            cache[actor_id] = embedding.detach().cpu()
    return cache


def score_pair_logits(
    model: HMMModel,
    pairs: Sequence[PairRecord],
    cache: Mapping[str, torch.Tensor],
) -> list[float]:
    logits: list[float] = []
    for pair in pairs:
        logit = model.score(cache[pair.source_id], cache[pair.target_id])
        logits.append(float(logit.item()))
    return logits


def probabilities_from_logits(logits: Sequence[float]) -> list[float]:
    values = torch.as_tensor(logits, dtype=torch.float32)
    return torch.sigmoid(values).tolist()


def score_pairs(
    model: HMMModel,
    pairs: Sequence[PairRecord],
    cache: Mapping[str, torch.Tensor],
) -> list[float]:
    """返回同一人物的正类概率，而不是未经 sigmoid 的余弦 logit。"""

    return probabilities_from_logits(score_pair_logits(model, pairs, cache))


def evaluate_pairs(
    pairs: Sequence[PairRecord],
    probabilities: Sequence[float],
    threshold: float,
) -> EvaluationResult:
    labels = [pair.label for pair in pairs]
    metrics = compute_binary_metrics(labels, probabilities, threshold)
    predictions = (np.asarray(probabilities) >= threshold).astype(np.int64).tolist()
    return EvaluationResult(labels, list(probabilities), predictions, metrics)


def save_predictions(
    path: str | Path,
    pairs: Sequence[PairRecord],
    probabilities: Sequence[float],
    threshold: float,
) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "source_id",
                "target_id",
                "label",
                "probability",
                "threshold",
                "prediction",
            ],
        )
        writer.writeheader()
        for pair, probability in zip(pairs, probabilities, strict=True):
            writer.writerow(
                {
                    "source_id": pair.source_id,
                    "target_id": pair.target_id,
                    "label": pair.label,
                    "probability": float(probability),
                    "threshold": float(threshold),
                    "prediction": int(probability >= threshold),
                }
            )
