#!/usr/bin/env python
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "tests" / "synthetic" / "dataset"


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def actor(platform: str, index: int) -> dict:
    actor_id = f"{platform}_{index:04d}"
    image_dir = OUTPUT_ROOT / platform / "images" / actor_id
    image_dir.mkdir(parents=True, exist_ok=True)
    image_paths: list[str] = []
    for suffix in ("jpg", "png", "webp"):
        path = image_dir / f"001.{suffix}"
        Image.new("RGB", (64, 64), (index * 30, 80, 160)).save(path)
        image_paths.append(path.relative_to(OUTPUT_ROOT).as_posix())
    video_dir = OUTPUT_ROOT / platform / "video_frames" / actor_id / "001"
    for clip_index in range(2):
        clip = video_dir / f"clip_{clip_index:03d}"
        clip.mkdir(parents=True, exist_ok=True)
        for frame_index in range(4):
            Image.new(
                "RGB", (64, 64), (index * 30, clip_index * 50, frame_index * 40)
            ).save(clip / f"frame_{frame_index:03d}.jpg")
    return {
        "actor_id": actor_id,
        "name": f"{platform}-actor-{index}",
        "platform": platform,
        "attributes": {"ignored": True},
        "intro": f"Synthetic biography for identity {index}.",
        "awards": [f"Synthetic award {index}"],
        "images": image_paths,
        "videos": [video_dir.relative_to(OUTPUT_ROOT).as_posix()],
    }


def main() -> None:
    actors = {platform: [actor(platform, index) for index in range(1, 5)] for platform in ("douban", "imdb")}
    for platform, rows in actors.items():
        write_jsonl(OUTPUT_ROOT / platform / "actors.jsonl", rows)
        edges = [
            {
                "center_id": row["actor_id"],
                "neighbors": [
                    actors[platform][(index + 1) % len(rows)]["actor_id"]
                ],
                "weights": [1.0],
            }
            for index, row in enumerate(rows)
        ]
        write_jsonl(OUTPUT_ROOT / platform / "edges.jsonl", edges)
    write_jsonl(
        OUTPUT_ROOT / "pairs" / "train.jsonl",
        [
            {"id1": "douban_0001", "id2": "imdb_0001", "label": 1},
            {"id1": "douban_0001", "id2": "imdb_0002", "label": 0},
            {"id1": "douban_0002", "id2": "imdb_0002", "label": 1},
            {"id1": "douban_0002", "id2": "imdb_0003", "label": 0},
        ],
    )
    write_jsonl(
        OUTPUT_ROOT / "pairs" / "val.jsonl",
        [
            {"id1": "douban_0003", "id2": "imdb_0003", "label": 1},
            {"id1": "douban_0003", "id2": "imdb_0004", "label": 0},
        ],
    )
    write_jsonl(
        OUTPUT_ROOT / "pairs" / "test.jsonl",
        [
            {"id1": "douban_0004", "id2": "imdb_0004", "label": 1},
            {"id1": "douban_0004", "id2": "imdb_0001", "label": 0},
        ],
    )
    print(f"Synthetic smoke dataset：{OUTPUT_ROOT}")


if __name__ == "__main__":
    main()