from pathlib import Path

import torch

from hmm.data.actor_dataset import build_text_units
from hmm.models.text_windows import build_token_windows, mean_pool_windows


def test_sliding_windows_cover_all_tokens() -> None:
    tokens = list(range(1000))
    windows = build_token_windows([tokens], window_size=510, stride=384)

    covered = {token for window in windows for token in window.token_ids}

    assert covered == set(tokens)
    assert [window.token_ids[0] for window in windows] == [0, 384, 768]
    assert windows[-1].token_ids[-1] == 999


def test_window_mean_pooling_preserves_text_unit_count() -> None:
    features = torch.tensor([[1.0, 3.0], [3.0, 5.0], [8.0, 10.0]])

    pooled = mean_pool_windows(features, owner_indices=[0, 0, 1], owner_count=2)

    assert torch.equal(pooled, torch.tensor([[2.0, 4.0], [8.0, 10.0]]))


def test_all_text_units_are_preserved_when_limit_is_none() -> None:
    raw = {
        "intro": "演员简介",
        "awards": [f"获奖记录{index}" for index in range(25)],
    }
    fields = {"introduction": "intro", "awards": "awards"}

    units, truncated = build_text_units(
        raw,
        fields,
        limit=None,
        overflow="preserve",
        source=Path("actors.jsonl"),
        line_number=1,
    )

    assert len(units) == 26
    assert units[-1] == "获奖记录24"
    assert truncated == 0