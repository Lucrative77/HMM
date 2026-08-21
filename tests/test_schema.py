from __future__ import annotations

from pathlib import Path

from PIL import Image

from hmm.data.actor_dataset import load_actor_file

from conftest import write_jsonl


def test_jsonl_field_mapping_and_text_dict(tmp_path: Path, actor_fields, preprocessing) -> None:
    image_path = tmp_path / "media" / "one.jpg"
    image_path.parent.mkdir(parents=True)
    Image.new("RGB", (8, 8), "red").save(image_path)
    video_path = tmp_path / "video"
    video_path.mkdir()
    path = write_jsonl(
        tmp_path / "actors.jsonl",
        [
            {
                "uid": "douban_1",
                "display_name": "演员",
                "site": "douban",
                "text": {"introduction": "简介", "awards": ["奖项一", "", "奖项二"]},
                "pictures": [str(image_path.relative_to(tmp_path))],
                "movies": [str(video_path.relative_to(tmp_path))],
                "attributes": {"gender": "ignored"},
            }
        ],
    )
    record = load_actor_file(
        path, "douban", tmp_path, actor_fields, preprocessing, seed=42, verify_images=True
    )[0]
    assert record.actor_id == "douban_1"
    assert record.text_units == ("简介", "奖项一", "奖项二")
    assert len(record.image_paths) == 1
    assert len(record.video_paths) == 1


def test_jpg_png_webp_mixed_loading(tmp_path: Path, actor_fields, preprocessing) -> None:
    media = tmp_path / "media"
    media.mkdir()
    paths = []
    for suffix in ("jpg", "png", "webp"):
        path = media / f"image.{suffix}"
        Image.new("RGB", (8, 8), "blue").save(path)
        paths.append(str(path.relative_to(tmp_path)))
    actor_path = write_jsonl(
        tmp_path / "actors.jsonl",
        [
            {
                "uid": "imdb_1",
                "display_name": "Actor",
                "site": "imdb",
                "bio": "Biography",
                "honors": [],
                "pictures": paths,
                "movies": [],
            }
        ],
    )
    record = load_actor_file(
        actor_path, "imdb", tmp_path, actor_fields, preprocessing, seed=42, verify_images=True
    )[0]
    assert {path.suffix.lower() for path in record.image_paths} == {".jpg", ".png", ".webp"}