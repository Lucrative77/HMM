from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import torch

from hmm.data.actor_dataset import ActorRecord

FEATURE_KEYS = (
    "text",
    "image",
    "video",
    "clip_ti_text",
    "clip_ti_image",
    "clip_tv_text",
    "clip_tv_video",
)


class FeatureCacheStore:
    def __init__(self, cache_dir: str | Path, expected_format: str | None = None) -> None:
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        self.actor_dir = self.cache_dir / "actors"
        self.metadata_path = self.cache_dir / "metadata.json"
        self.expected_format = expected_format

    def actor_path(self, actor_id: str) -> Path:
        safe = actor_id.replace("/", "__")
        return self.actor_dir / f"{safe}.pt"

    def write_actor(self, record: ActorRecord, features: Mapping[str, torch.Tensor], stats: Mapping[str, Any]) -> None:
        self.actor_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": self.expected_format,
            "actor_id": record.actor_id,
            "platform": record.platform,
            "text_units": len(record.text_units),
            "images": int(features["image"].shape[0]),
            "videos": int(features["video"].shape[0]),
            "padded_video_frames": int(stats.get("padded_video_frames", 0)),
            "features": {key: features[key].detach().cpu().to(torch.float16) for key in FEATURE_KEYS},
        }
        torch.save(payload, self.actor_path(record.actor_id))

    def read_actor(self, record: ActorRecord, device: torch.device) -> dict[str, Any]:
        path = self.actor_path(record.actor_id)
        if not path.is_file():
            raise FileNotFoundError(f"缺少 actor 特征缓存: {path}。请先运行 scripts/encode_features.py")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if self.expected_format is not None and payload.get("format") != self.expected_format:
            raise ValueError(
                f"特征缓存格式不匹配: {path}。期望 {self.expected_format}，"
                f"实际 {payload.get('format')}。请重新运行 scripts/encode_features.py"
            )
        if payload.get("actor_id") != record.actor_id:
            raise ValueError(f"特征缓存 actor_id 不匹配: {path}")
        features = payload["features"]
        return {
            "actor_id": payload["actor_id"],
            "platform": payload.get("platform", record.platform),
            "text_units": int(payload.get("text_units", 0)),
            "images": int(payload.get("images", features["image"].shape[0])),
            "videos": int(payload.get("videos", features["video"].shape[0])),
            "padded_video_frames": int(payload.get("padded_video_frames", 0)),
            "features": {key: features[key].to(device=device, dtype=torch.float32) for key in FEATURE_KEYS},
        }

    def write_metadata(self, metadata: Mapping[str, Any]) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with self.metadata_path.open("w", encoding="utf-8") as handle:
            json.dump(dict(metadata), handle, ensure_ascii=False, indent=2)

    def read_metadata(self) -> dict[str, Any]:
        if not self.metadata_path.is_file():
            raise FileNotFoundError(f"缺少特征缓存 metadata.json: {self.metadata_path}")
        with self.metadata_path.open("r", encoding="utf-8") as handle:
            loaded = json.load(handle)
        if not isinstance(loaded, dict):
            raise ValueError(f"特征缓存 metadata.json 顶层必须是对象: {self.metadata_path}")
        if self.expected_format is not None and loaded.get("format") != self.expected_format:
            raise ValueError(
                f"特征缓存 metadata 格式不匹配: {self.metadata_path}。"
                f"期望 {self.expected_format}，实际 {loaded.get('format')}。请重新离线编码"
            )
        return loaded