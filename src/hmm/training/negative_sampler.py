from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

from hmm.data.pair_dataset import PairRecord


@dataclass(frozen=True)
class BPRTriplet:
    source_id: str
    positive_target_id: str
    negative_target_ids: tuple[str, ...]
    negative_sources: tuple[str, ...]


class EpochNegativeSampler:
    """每个正对抽 K 个负例（默认 1，保持原有行为）。

    K > 1 时模型每轮同时对比多个负例，避免单个随机负例造成的弱信号，
    并让负例分数被真正压低（缓解“全部判正”倾向）。
    """

    def __init__(
        self,
        train_pairs: Sequence[PairRecord],
        seed: int,
        negative_samples_per_positive: int = 1,
    ) -> None:
        if negative_samples_per_positive < 1:
            raise ValueError("negative_samples_per_positive 必须 >= 1")
        self.seed = int(seed)
        self.negative_samples_per_positive = int(negative_samples_per_positive)
        self.positives = [pair for pair in train_pairs if pair.label == 1]
        self.known_positive_targets: dict[str, set[str]] = defaultdict(set)
        self.explicit_negatives: dict[str, list[str]] = defaultdict(list)
        self.training_target_candidates = sorted({pair.target_id for pair in train_pairs})
        for pair in train_pairs:
            if pair.label == 1:
                self.known_positive_targets[pair.source_id].add(pair.target_id)
            else:
                self.explicit_negatives[pair.source_id].append(pair.target_id)
        for source_id in self.explicit_negatives:
            self.explicit_negatives[source_id] = sorted(set(self.explicit_negatives[source_id]))

    def _sample_negatives(
        self, rng: random.Random, source_id: str
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        excluded = set(self.known_positive_targets.get(source_id, ()))
        explicit = [
            target for target in self.explicit_negatives.get(source_id, ()) if target not in excluded
        ]
        if explicit:
            pool = explicit
            source_label = "train_explicit_negative"
        else:
            pool = [target for target in self.training_target_candidates if target not in excluded]
            source_label = "train_candidate_fallback"
        if not pool:
            raise RuntimeError(f"源账户 {source_id} 没有可用负目标")
        k = min(self.negative_samples_per_positive, len(pool))
        negatives = tuple(rng.sample(pool, k))
        return negatives, tuple([source_label] * k)

    def sample_epoch(self, epoch: int, shuffle: bool = True) -> list[BPRTriplet]:
        rng = random.Random(self.seed + int(epoch))
        positives = list(self.positives)
        if shuffle:
            rng.shuffle(positives)
        triplets: list[BPRTriplet] = []
        for pair in positives:
            negatives, sources = self._sample_negatives(rng, pair.source_id)
            triplets.append(
                BPRTriplet(
                    source_id=pair.source_id,
                    positive_target_id=pair.target_id,
                    negative_target_ids=negatives,
                    negative_sources=sources,
                )
            )
        return triplets


def batch_triplets(triplets: Sequence[BPRTriplet], batch_size: int) -> Iterable[list[BPRTriplet]]:
    for start in range(0, len(triplets), batch_size):
        yield list(triplets[start : start + batch_size])