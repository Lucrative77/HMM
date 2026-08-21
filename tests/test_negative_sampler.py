from __future__ import annotations

from hmm.data.pair_dataset import PairRecord
from hmm.training.negative_sampler import EpochNegativeSampler


PAIRS = [
    PairRecord("s1", "t1", 1),
    PairRecord("s2", "t2", 1),
    PairRecord("s1", "t3", 0),
    PairRecord("s1", "t4", 0),
    PairRecord("s2", "t5", 0),
]


def test_single_negative_keeps_legacy_behavior() -> None:
    sampler = EpochNegativeSampler(PAIRS, seed=42, negative_samples_per_positive=1)
    triplets = sampler.sample_epoch(epoch=1)
    assert len(triplets) == 2
    for triplet in triplets:
        assert len(triplet.negative_target_ids) == 1
        # 负例不能是已知正目标
        assert triplet.negative_target_ids[0] not in {"t1", "t2"}
        assert triplet.negative_target_ids[0] != triplet.positive_target_id


def test_multiple_negatives_per_positive() -> None:
    sampler = EpochNegativeSampler(PAIRS, seed=42, negative_samples_per_positive=4)
    triplets = sampler.sample_epoch(epoch=1)
    for triplet in triplets:
        assert len(triplet.negative_target_ids) == len(triplet.negative_sources)
        # 负例互不重复
        assert len(set(triplet.negative_target_ids)) == len(triplet.negative_target_ids)
        for negative_id in triplet.negative_target_ids:
            assert negative_id != triplet.positive_target_id
            assert negative_id not in {"t1", "t2"}
    # 显式负例优先
    s1 = next(t for t in triplets if t.source_id == "s1")
    assert set(s1.negative_target_ids) <= {"t3", "t4"}


def test_negative_samples_per_positive_rejects_zero() -> None:
    try:
        EpochNegativeSampler(PAIRS, seed=42, negative_samples_per_positive=0)
    except ValueError:
        pass
    else:
        raise AssertionError("应为 0 抛 ValueError")