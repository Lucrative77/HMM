from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from PIL import Image, UnidentifiedImageError

from utils.config import data_path

SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass(frozen=True)
class ActorRecord:
    actor_id: str
    name: str
    platform: str
    text_units: tuple[str, ...]
    image_paths: tuple[Path, ...]
    video_paths: tuple[Path, ...]
    declared_image_count: int
    declared_video_count: int
    invalid_image_paths: tuple[Path, ...] = ()
    invalid_video_paths: tuple[Path, ...] = ()
    truncated_text_units: int = 0

    @property
    def modality_mask(self) -> tuple[bool, bool, bool]:
        return bool(self.text_units), bool(self.image_paths), bool(self.video_paths)


class ActorRepository:
    def __init__(self, records: Iterable[ActorRecord]):
        items = tuple(records)
        by_id = {record.actor_id: record for record in items}
        if len(by_id) != len(items):
            raise ValueError("演员文件中存在重复 actor_id")
        self._records = by_id
        self._platform_ids: dict[str, list[str]] = {}
        for record in items:
            self._platform_ids.setdefault(record.platform, []).append(record.actor_id)
        for values in self._platform_ids.values():
            values.sort()

    def __len__(self) -> int:
        return len(self._records)

    def __contains__(self, actor_id: str) -> bool:
        return actor_id in self._records

    def __getitem__(self, actor_id: str) -> ActorRecord:
        return self._records[actor_id]

    def ids(self, platform: str | None = None) -> list[str]:
        return sorted(self._records) if platform is None else list(self._platform_ids.get(platform, ()))

    def records(self, platform: str | None = None) -> list[ActorRecord]:
        return [self._records[actor_id] for actor_id in self.ids(platform)]


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _stable_sample(values: Sequence[Path], limit: int | None, seed: int, key: str) -> tuple[Path, ...]:
    ordered = tuple(sorted(values))
    if limit is None or limit <= 0 or len(ordered) <= limit:
        return ordered
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    indices = sorted(rng.sample(range(len(ordered)), limit))
    return tuple(ordered[index] for index in indices)


def image_is_decodable(path: Path) -> bool:
    if path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES or not path.is_file():
        return False
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError):
        return False


def load_rgb_image(path: Path) -> Image.Image | None:
    try:
        with Image.open(path) as image:
            return image.convert("RGB")
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError):
        return None


def _normalize_text_sequence(
    value: object,
    source: Path,
    line_number: int,
    field_name: str,
) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value.strip(),) if value.strip() else ()
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{source}:{line_number} {field_name} 必须是字符串或数组")
    normalized: list[str] = []
    for item in value:
        if item is None:
            continue
        if not isinstance(item, str):
            raise ValueError(f"{source}:{line_number} {field_name} 数组元素必须是字符串")
        text = item.strip()
        if text:
            normalized.append(text)
    return tuple(normalized)


def build_text_units(
    raw: Mapping[str, Any],
    fields: Mapping[str, str],
    limit: int | None,
    overflow: str,
    source: Path,
    line_number: int,
) -> tuple[tuple[str, ...], int]:
    texts_field = fields.get("texts", "texts")
    if texts_field in raw:
        units = list(
            _normalize_text_sequence(raw.get(texts_field), source, line_number, texts_field)
        )
    else:
        # 兼容旧数据：intro + awards，或 text 字符串/对象。
        introduction = raw.get(fields.get("introduction", "intro"), "")
        awards = raw.get(fields.get("awards", "awards"))
        if (not introduction and awards is None) and "text" in raw:
            text = raw["text"]
            if isinstance(text, str):
                introduction = text
            elif isinstance(text, Mapping):
                introduction = text.get("introduction", text.get("intro", ""))
                awards = text.get("awards")
            elif text is not None:
                raise ValueError(f"{source}:{line_number} text 必须是字符串或对象")
        units = list(
            _normalize_text_sequence(introduction, source, line_number, "intro")
        )
        units.extend(_normalize_text_sequence(awards, source, line_number, "awards"))
    if limit is None or limit <= 0 or len(units) <= limit:
        return tuple(units), 0
    if overflow == "preserve":
        return tuple(units), 0
    if overflow != "truncate":
        raise ValueError(f"不支持的文本超限策略: {overflow}")
    return tuple(units[:limit]), len(units) - limit


def _resolve_media_paths(
    value: object,
    dataset_root: Path,
    source: Path,
    line_number: int,
    field_name: str,
) -> tuple[Path, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{source}:{line_number} {field_name} 必须是路径数组")
    resolved: list[Path] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{source}:{line_number} {field_name} 包含非法路径")
        candidate = Path(item).expanduser()
        path = candidate.resolve() if candidate.is_absolute() else (dataset_root / candidate).resolve()
        if not _is_relative_to(path, dataset_root):
            raise ValueError(f"{source}:{line_number} 媒体路径越出 Dataset: {path}")
        resolved.append(path)
    return tuple(resolved)


def load_actor_file(
    path: Path,
    expected_platform: str,
    dataset_root: Path,
    fields: Mapping[str, str],
    preprocessing: Mapping[str, Any],
    seed: int,
    verify_images: bool = True,
) -> list[ActorRecord]:
    if not path.is_file():
        raise FileNotFoundError(f"演员文件不存在: {path}")
    records: list[ActorRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            if not isinstance(raw, Mapping):
                raise ValueError(f"{path}:{line_number} 必须是 JSON 对象")
            actor_id = str(raw[fields["id"]]).strip()
            platform = str(raw[fields["platform"]]).strip()
            if not actor_id:
                raise ValueError(f"{path}:{line_number} actor_id 不能为空")
            if platform != expected_platform:
                raise ValueError(f"{path}:{line_number} 平台 {platform} 与预期 {expected_platform} 不一致")
            max_text_units_value = preprocessing.get("max_text_units_per_user")
            max_text_units = None if max_text_units_value is None else int(max_text_units_value)
            text_units, truncated = build_text_units(
                raw,
                fields,
                max_text_units,
                str(preprocessing.get("text_overflow", "truncate")),
                path,
                line_number,
            )
            declared_images = _resolve_media_paths(
                raw.get(fields["images"]), dataset_root, path, line_number, fields["images"]
            )
            if verify_images:
                valid_images = tuple(
                    image_path for image_path in declared_images if image_is_decodable(image_path)
                )
            else:
                valid_images = tuple(image_path for image_path in declared_images if image_path.is_file())
            valid_image_set = set(valid_images)
            invalid_images = tuple(
                image_path for image_path in declared_images if image_path not in valid_image_set
            )
            max_images_value = preprocessing.get("max_images_per_user")
            max_images = None if max_images_value is None else int(max_images_value)
            sampled_images = _stable_sample(valid_images, max_images, seed, f"{actor_id}:images")
            declared_videos = _resolve_media_paths(
                raw.get(fields.get("videos", "videos")),
                dataset_root,
                path,
                line_number,
                fields.get("videos", "videos"),
            )
            valid_videos = tuple(video for video in declared_videos if video.is_dir() or video.is_file())
            valid_video_set = set(valid_videos)
            invalid_videos = tuple(video for video in declared_videos if video not in valid_video_set)
            max_videos_value = preprocessing.get("max_videos_per_user")
            max_videos = None if max_videos_value is None else int(max_videos_value)
            sampled_videos = _stable_sample(valid_videos, max_videos, seed, f"{actor_id}:videos")
            records.append(
                ActorRecord(
                    actor_id=actor_id,
                    name=str(raw.get(fields["name"], "")).strip(),
                    platform=platform,
                    text_units=text_units,
                    image_paths=sampled_images,
                    video_paths=sampled_videos,
                    declared_image_count=len(declared_images),
                    declared_video_count=len(declared_videos),
                    invalid_image_paths=invalid_images,
                    invalid_video_paths=invalid_videos,
                    truncated_text_units=truncated,
                )
            )
    return records


def load_actor_repository(config: Mapping[str, Any], verify_images: bool = True) -> ActorRepository:
    root = Path(config["project"]["data_root"])
    fields = config["fields"]["actor"]
    preprocessing = config["preprocessing"]
    seed = int(config["seed"])
    source_platform = config["project"]["source_platform"]
    target_platform = config["project"]["target_platform"]
    records = load_actor_file(
        data_path(config, "source_actors"), source_platform, root, fields, preprocessing, seed, verify_images
    )
    records.extend(
        load_actor_file(
            data_path(config, "target_actors"), target_platform, root, fields, preprocessing, seed, verify_images
        )
    )
    return ActorRepository(records)
