from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from PIL import Image, UnidentifiedImageError

from utils.config import data_path

SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
FORBIDDEN_TEXT_FIELDS = frozenset(
    {"attribute", "attributes", "intro", "awards", "trivia", "topics", "text"}
)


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
        raise ValueError(f"{source}:{line_number} {field_name} 不能为 null，缺少文本应使用空数组")
    if not isinstance(value, list):
        raise ValueError(f"{source}:{line_number} {field_name} 必须是字符串数组")
    normalized: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ValueError(f"{source}:{line_number} {field_name} 数组元素必须是字符串")
        text = item.strip()
        if not text or text.casefold() == "null":
            raise ValueError(
                f"{source}:{line_number} {field_name} 不允许 null、空字符串或字符串 'null'"
            )
        normalized.append(text)
    return tuple(normalized)


def build_text_units(
    raw: Mapping[str, Any],
    fields: Mapping[str, str],
    source: Path,
    line_number: int,
) -> tuple[tuple[str, ...], int]:
    texts_field = fields.get("texts", "texts")
    forbidden = sorted(FORBIDDEN_TEXT_FIELDS.intersection(raw))
    if forbidden:
        raise ValueError(
            f"{source}:{line_number} 禁止使用独立旧文本字段: {forbidden}；只能读取 {texts_field}"
        )
    if texts_field not in raw:
        raise ValueError(f"{source}:{line_number} 缺少必填字段 {texts_field}")
    return _normalize_text_sequence(raw[texts_field], source, line_number, texts_field), 0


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
            text_units, truncated = build_text_units(
                raw,
                fields,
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
            declared_videos = _resolve_media_paths(
                raw.get(fields.get("videos", "videos")),
                dataset_root,
                path,
                line_number,
                fields.get("videos", "videos"),
            )
            valid_videos = tuple(video for video in declared_videos if video.is_dir())
            valid_video_set = set(valid_videos)
            invalid_videos = tuple(video for video in declared_videos if video not in valid_video_set)
            raw_name = raw.get(fields["name"])
            if raw_name is None:
                name = ""
            elif not isinstance(raw_name, str) or not raw_name.strip() or raw_name.strip().casefold() == "null":
                raise ValueError(
                    f"{path}:{line_number} name 缺失时必须使用 JSON null，不能使用空字符串或 'null'"
                )
            else:
                name = raw_name.strip()
            records.append(
                ActorRecord(
                    actor_id=actor_id,
                    name=name,
                    platform=platform,
                    text_units=text_units,
                    image_paths=valid_images,
                    video_paths=valid_videos,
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
    source_platform = config["project"]["source_platform"]
    target_platform = config["project"]["target_platform"]
    records = load_actor_file(
        data_path(config, "source_actors"), source_platform, root, fields, verify_images
    )
    records.extend(
        load_actor_file(
            data_path(config, "target_actors"), target_platform, root, fields, verify_images
        )
    )
    return ActorRepository(records)
