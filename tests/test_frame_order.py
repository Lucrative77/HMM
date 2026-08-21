from __future__ import annotations

from pathlib import Path

from PIL import Image

from hmm.data.frame_loader import discover_ordered_frames, uniform_sample_indices


def test_video_frames_follow_numeric_clip_and_frame_order(tmp_path: Path) -> None:
    video = tmp_path / "video"
    for clip_name, frame_names in {
        "clip_10": ["frame_10.jpg", "frame_2.jpg"],
        "clip_2": ["frame_11.jpg", "frame_1.jpg"],
    }.items():
        clip = video / clip_name
        clip.mkdir(parents=True)
        for frame_name in frame_names:
            Image.new("RGB", (4, 4)).save(clip / frame_name)
    ordered = [path.relative_to(video).as_posix() for path in discover_ordered_frames(video)]
    assert ordered == [
        "clip_2/frame_1.jpg",
        "clip_2/frame_11.jpg",
        "clip_10/frame_2.jpg",
        "clip_10/frame_10.jpg",
    ]


def test_short_video_padding_is_deterministic() -> None:
    assert uniform_sample_indices(3, 6, "last") == (0, 1, 2, 2, 2, 2)
    assert uniform_sample_indices(3, 6, "repeat") == (0, 1, 2, 0, 1, 2)
    assert uniform_sample_indices(3, 6, "last") == uniform_sample_indices(3, 6, "last")