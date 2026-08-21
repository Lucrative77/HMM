from __future__ import annotations

import pytest

from hmm.data.pair_dataset import PairRecord
from hmm.data.validators import assert_no_pair_leakage


def test_pair_splits_accept_disjoint_pairs() -> None:
    assert_no_pair_leakage(
        {
            "train": [PairRecord("d1", "i1", 1), PairRecord("d1", "i2", 0)],
            "validation": [PairRecord("d2", "i2", 1)],
            "test": [PairRecord("d3", "i3", 1)],
        }
    )


def test_pair_splits_reject_unordered_overlap() -> None:
    with pytest.raises(ValueError, match="划分存在重复"):
        assert_no_pair_leakage(
            {
                "train": [PairRecord("d1", "i1", 1)],
                "validation": [PairRecord("i1", "d1", 1)],
                "test": [],
            }
        )


def test_pair_splits_reject_conflicting_labels() -> None:
    with pytest.raises(ValueError, match="标签冲突"):
        assert_no_pair_leakage(
            {
                "train": [PairRecord("d1", "i1", 1)],
                "validation": [PairRecord("d1", "i1", 0)],
                "test": [],
            }
        )