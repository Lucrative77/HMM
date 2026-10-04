from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

from .actor_dataset import SUPPORTED_IMAGE_SUFFIXES, load_rgb_image

_DIGIT_PATTERN = re.compile(r"(\d+)")
_RAW_VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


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


def discover_ordered_frames(video_path: Path) -> tuple[Path, ...]:
    """将一个视频目录下的全部片段展开为按时间排序的完整帧序列。"""

    if video_path.is_file() and video_path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES:
        return (video_path,)
    if not video_path.is_dir():
        return ()
    clip_directories = sorted(
        (item for item in video_path.iterdir() if item.is_dir() and item.name.startswith("clip_")),
        key=natural_key,
    )
    if clip_directories:
        frames: list[Path] = []
        for clip_directory in clip_directories:
            frames.extend(
                sorted(
                    (
                        item
                        for item in clip_directory.iterdir()
                        if item.is_file() and item.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
                    ),
                    key=natural_key,
                )
            )
        return tuple(frames)
    return tuple(
        sorted(
            (
                item
                for item in video_path.iterdir()
                if item.is_file() and item.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
            ),
            key=natural_key,
        )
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


def _load_raw_video(
    video_path: Path,
    required_frames: int,
    padding: str,
) -> SampledVideo | None:
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0:
            return None
        indices = uniform_sample_indices(frame_count, required_frames, padding)
        frames: list[Image.Image] = []
        loaded_indices: list[int] = []
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            success, frame = capture.read()
            if not success:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(rgb))
            loaded_indices.append(index)
        if not frames:
            return None
        if len(frames) < required_frames:
            frames.extend([frames[-1]] * (required_frames - len(frames)))
            loaded_indices.extend([loaded_indices[-1]] * (required_frames - len(loaded_indices)))
        return SampledVideo(
            video_path=video_path,
            frame_paths=tuple(video_path for _ in loaded_indices),
            frames=tuple(frames),
            original_frame_count=frame_count,
            padded_frame_count=max(0, required_frames - frame_count),
        )
    finally:
        capture.release()


def load_sampled_video(
    video_path: Path,
    required_frames: int,
    padding: str = "last",
) -> SampledVideo | None:
    """将一个完整视频（或其全部预抽帧片段）编码为一个固定长度输入。"""

    if video_path.is_file() and video_path.suffix.lower() in _RAW_VIDEO_SUFFIXES:
        return _load_raw_video(video_path, required_frames, padding)
    ordered = discover_ordered_frames(video_path)
    decoded_paths: list[Path] = []
    decoded_frames: list[Image.Image] = []
    for path in ordered:
        image = load_rgb_image(path)
        if image is not None:
            decoded_paths.append(path)
            decoded_frames.append(image)
    if not decoded_frames:
        return None
    indices = uniform_sample_indices(len(decoded_frames), required_frames, padding)
    return SampledVideo(
        video_path=video_path,
        frame_paths=tuple(decoded_paths[index] for index in indices),
        frames=tuple(decoded_frames[index] for index in indices),
        original_frame_count=len(decoded_frames),
        padded_frame_count=max(0, required_frames - len(decoded_frames)),
    )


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
    """只限制融合笛卡尔积规模，不丢弃已编码的文本、图片或完整视频。"""

    if limit is None or limit <= 0 or total <= limit:
        return tuple(range(total))
    import hashlib
    import random

    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    return tuple(sorted(rng.sample(range(total), int(limit))))
