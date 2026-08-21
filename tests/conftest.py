from __future__ import annotations

import json
from pathlib import Path

import pytest


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


@pytest.fixture
def actor_fields() -> dict[str, str]:
    return {
        "id": "uid",
        "name": "display_name",
        "platform": "site",
        "introduction": "bio",
        "awards": "honors",
        "images": "pictures",
        "videos": "movies",
    }


@pytest.fixture
def preprocessing() -> dict:
    return {
        "max_text_units_per_user": 20,
        "text_overflow": "truncate",
        "max_images_per_user": 10,
        "max_videos_per_user": None,
    }