from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image

from .actor_dataset import SUPPORTED_IMAGE_SUFFIXES, load_rgb_image

_DIGIT_PATTERN = re.compile(r"(\d+)")


@dataclass(frozen=True)
class SampledVideo:
    video_path: Path
    frame_paths: tuple[Path, ...]
    frames: tuple[Image.Image, ...]
    original_frame_count: int
    padded_frame_count: int


def natural_key(path: Path | str) -> tuple[object, ...]:
    text = Path(path).name if isinstance(path, Path) else str(path)
    return tuple(int(part) if part.isdigit() else part.lower() for part in _DIGIT_PATTERN.split(text))


def discover_ordered_segments(
    video_path: Path,
) -> tuple[tuple[Path, tuple[Path, ...]], ...]:
    """按 clip_XXX、frame_XXX 的时间顺序返回预抽帧片段。"""

    if not video_path.is_dir():
        return ()
    clip_directories = sorted(
        (item for item in video_path.iterdir() if item.is_dir() and item.name.startswith("clip_")),
        key=natural_key,
    )
    segments: list[tuple[Path, tuple[Path, ...]]] = []
    for clip_directory in clip_directories:
        frames = tuple(
            sorted(
                (
                    item
                    for item in clip_directory.iterdir()
                    if item.is_file() and item.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
                ),
                key=natural_key,
            )
        )
        if frames:
            segments.append((clip_directory, frames))
    return tuple(segments)


def discover_ordered_frames(video_path: Path) -> tuple[Path, ...]:
    return tuple(
        frame
        for _, frames in discover_ordered_segments(video_path)
        for frame in frames
    )


def uniform_sample_indices(
    frame_count: int,
    required_frames: int,
    padding: str = "last",
) -> tuple[int, ...]:
    if frame_count <= 0:
        return ()
    if required_frames <= 0:
        raise ValueError("required_frames 必须为正整数")
    if frame_count >= required_frames:
        return tuple(np.linspace(0, frame_count - 1, required_frames).round().astype(int).tolist())
    if padding == "last":
        return tuple(range(frame_count)) + (frame_count - 1,) * (required_frames - frame_count)
    if padding == "repeat":
        return tuple(index % frame_count for index in range(required_frames))
    raise ValueError(f"不支持的视频填充策略: {padding}")


def _decode_segment(
    clip_directory: Path,
    frame_paths: Sequence[Path],
    required_frames: int,
    padding: str,
) -> SampledVideo | None:
    decoded_paths: list[Path] = []
    decoded_frames: list[Image.Image] = []
    for path in frame_paths:
        image = load_rgb_image(path)
        if image is not None:
            decoded_paths.append(path)
            decoded_frames.append(image)
    if not decoded_frames:
        return None
    indices = uniform_sample_indices(len(decoded_frames), required_frames, padding)
    return SampledVideo(
        video_path=clip_directory,
        frame_paths=tuple(decoded_paths[index] for index in indices),
        frames=tuple(decoded_frames[index] for index in indices),
        original_frame_count=len(decoded_frames),
        padded_frame_count=max(0, required_frames - len(decoded_frames)),
    )


def load_video_segments(
    video_path: Path,
    required_frames: int,
    padding: str = "last",
) -> list[SampledVideo]:
    """每个 clip_XXX 独立形成一个模型输入，不跨片段混采帧。"""

    loaded: list[SampledVideo] = []
    for clip_directory, frame_paths in discover_ordered_segments(video_path):
        segment = _decode_segment(
            clip_directory,
            frame_paths,
            required_frames,
            padding,
        )
        if segment is not None:
            loaded.append(segment)
    return loaded


def count_frames(video_paths: Iterable[Path]) -> tuple[int, int]:
    paths = [frame for video in video_paths for frame in discover_ordered_frames(video)]
    return len(paths), sum(load_rgb_image(path) is not None for path in paths)


def tuple_count(text_count: int, image_count: int, video_count: int) -> int:
    return max(1, text_count) * max(1, image_count) * max(1, video_count)


def deterministic_tuple_indices(
    total: int,
    limit: int | None,
    seed: int,
    key: str,
) -> tuple[int, ...]:
    """只限制融合笛卡尔积规模，不丢弃已编码的文本、图片或视频片段。"""

    if limit is None or limit <= 0 or total <= limit:
        return tuple(range(total))
    import hashlib
    import random

    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    return tuple(sorted(rng.sample(range(total), int(limit))))
