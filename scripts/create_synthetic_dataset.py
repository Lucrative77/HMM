from __future__ import annotations

import json
from pathlib import Path

from PIL import Image


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def create_synthetic_dataset(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for platform_index, platform in enumerate(("douban", "imdb")):
        actors = []
        edges = []
        for identity in range(1, 7):
            actor_id = f"{platform}_{identity:04d}"
            image_relative = f"{platform}/images/{actor_id}/001.png"
            video_relative = f"{platform}/video_frames/{actor_id}/001"
            image_path = root / image_relative
            image_path.parent.mkdir(parents=True, exist_ok=True)
            color = (identity * 30, platform_index * 80 + 30, 255 - identity * 20)
            Image.new("RGB", (32, 32), color).save(image_path)
            clip_dir = root / video_relative / "clip_000"
            clip_dir.mkdir(parents=True, exist_ok=True)
            for frame in range(4):
                Image.new("RGB", (32, 32), tuple(min(255, value + frame) for value in color)).save(
                    clip_dir / f"frame_{frame:03d}.jpg"
                )
            actors.append(
                {
                    "actor_id": actor_id,
                    "name": f"actor {identity}",
                    "platform": platform,
                    "attributes": {},
                    "intro": f"identity {identity} platform {platform}",
                    "awards": [f"award {identity}"],
                    "images": [image_relative],
                    "videos": [video_relative],
                }
            )
            neighbors = [
                f"{platform}_{value:04d}"
                for value in range(1, 7)
                if value != identity
            ][:2]
            edges.append({"center_id": actor_id, "neighbors": neighbors, "weights": [1.0] * len(neighbors)})
        _write_jsonl(root / platform / "actors.jsonl", actors)
        _write_jsonl(root / platform / "edges.jsonl", edges)

    train = []
    for identity in range(1, 5):
        train.extend(
            [
                {"id1": f"douban_{identity:04d}", "id2": f"imdb_{identity:04d}", "label": 1},
                {"id1": f"douban_{identity:04d}", "id2": f"imdb_{(identity % 4) + 1:04d}", "label": 0},
            ]
        )
    validation = [
        {"id1": "douban_0005", "id2": "imdb_0005", "label": 1},
        {"id1": "douban_0005", "id2": "imdb_0001", "label": 0},
        {"id1": "douban_0005", "id2": "imdb_0002", "label": 0},
        {"id1": "douban_0005", "id2": "imdb_0003", "label": 0},
    ]
    test = [
        {"id1": "douban_0006", "id2": "imdb_0006", "label": 1},
        {"id1": "douban_0006", "id2": "imdb_0001", "label": 0},
        {"id1": "douban_0006", "id2": "imdb_0002", "label": 0},
        {"id1": "douban_0006", "id2": "imdb_0003", "label": 0},
    ]
    _write_jsonl(root / "pairs" / "train.jsonl", train)
    _write_jsonl(root / "pairs" / "val.jsonl", validation)
    _write_jsonl(root / "pairs" / "test.jsonl", test)
    return root


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    print(create_synthetic_dataset(project_root / "cache" / "synthetic_dataset"))