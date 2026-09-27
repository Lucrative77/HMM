from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

from data.pair_dataset import PairRecord


@dataclass(frozen=True)
class BPRTriplet:
    source_id: str
    positive_target_id: str
    negative_target_ids: tuple[str, ...]
    negative_sources: tuple[str, ...]


class EpochNegativeSampler:
    """仅使用训练集中明确标注的负目标构造 BPR 三元组。

    同一源账号存在显式负例时全部使用；没有显式负例的正对不参与 BPR，
    不再把未标注的候选目标当作隐式负例或伪标签。
    """

    def __init__(
        self,
        train_pairs: Sequence[PairRecord],
        seed: int,
    ) -> None:
        self.seed = int(seed)
        self.positives = [pair for pair in train_pairs if pair.label == 1]
        self.known_positive_targets: dict[str, set[str]] = defaultdict(set)
        self.explicit_negatives: dict[str, list[str]] = defaultdict(list)
        for pair in train_pairs:
            if pair.label == 1:
                self.known_positive_targets[pair.source_id].add(pair.target_id)
            else:
                self.explicit_negatives[pair.source_id].append(pair.target_id)
        for source_id in self.explicit_negatives:
            self.explicit_negatives[source_id] = sorted(set(self.explicit_negatives[source_id]))

    def _explicit_negative_targets(self, source_id: str) -> tuple[str, ...]:
        excluded = set(self.known_positive_targets.get(source_id, ()))
        return tuple(
            target
            for target in self.explicit_negatives.get(source_id, ())
            if target not in excluded
        )

    def sample_epoch(self, epoch: int, shuffle: bool = True) -> list[BPRTriplet]:
        rng = random.Random(self.seed + int(epoch))
        positives = list(self.positives)
        if shuffle:
            rng.shuffle(positives)
        triplets: list[BPRTriplet] = []
        for pair in positives:
            negatives = self._explicit_negative_targets(pair.source_id)
            if not negatives:
                continue
            triplets.append(
                BPRTriplet(
                    source_id=pair.source_id,
                    positive_target_id=pair.target_id,
                    negative_target_ids=negatives,
                    negative_sources=tuple("train_explicit_negative" for _ in negatives),
                )
            )
        return triplets


def batch_triplets(triplets: Sequence[BPRTriplet], batch_size: int) -> Iterable[list[BPRTriplet]]:
    for start in range(0, len(triplets), batch_size):
        yield list(triplets[start : start + batch_size])
