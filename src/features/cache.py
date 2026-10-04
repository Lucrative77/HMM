from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import torch

from data.actor_dataset import ActorRecord

FEATURE_KEYS = (
    "text",
    "image",
    "video",
    "clip_ti_text",
    "clip_ti_image",
    "clip_tv_text",
    "clip_tv_video",
)


def _path_marker(path: Path) -> dict[str, Any]:
    try:
        stat = path.stat()
    except OSError:
        return {"path": str(path), "missing": True}
    marker: dict[str, Any] = {
        "path": str(path),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "is_dir": path.is_dir(),
    }
    if path.is_dir():
        try:
            marker["children"] = [
                (child.name, int(child.stat().st_mtime_ns))
                for child in sorted(path.iterdir())
            ]
        except OSError:
            marker["children_unreadable"] = True
    return marker


def actor_input_signature(record: ActorRecord) -> str:
    """标识会影响该 actor 离线特征的文本与媒体输入。"""

    source = {
        "actor_id": record.actor_id,
        "platform": record.platform,
        "texts": list(record.text_units),
        "images": [_path_marker(path) for path in record.image_paths],
        "videos": [_path_marker(path) for path in record.video_paths],
    }
    encoded = json.dumps(source, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class FeatureCacheStore:
    def __init__(self, cache_dir: str | Path, expected_format: str | None = None) -> None:
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        self.actor_dir = self.cache_dir / "actors"
        self.metadata_path = self.cache_dir / "metadata.json"
        self.expected_format = expected_format

    def actor_path(self, actor_id: str) -> Path:
        safe = actor_id.replace("/", "__")
        return self.actor_dir / f"{safe}.pt"

    def write_actor(
        self,
        record: ActorRecord,
        features: Mapping[str, torch.Tensor],
        stats: Mapping[str, Any],
    ) -> None:
        self.actor_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": self.expected_format,
            "actor_id": record.actor_id,
            "platform": record.platform,
            "input_signature": actor_input_signature(record),
            "text_units": len(record.text_units),
            "images": int(features["image"].shape[0]),
            "videos": int(features["video"].shape[0]),
            "padded_video_frames": int(stats.get("padded_video_frames", 0)),
            "features": {key: features[key].detach().cpu().to(torch.float16) for key in FEATURE_KEYS},
        }
        video_encoding = stats.get("video_encoding")
        if isinstance(video_encoding, Mapping):
            payload["video_encoding"] = dict(video_encoding)
        output = self.actor_path(record.actor_id)
        temporary = output.with_suffix(output.suffix + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(output)

    def write_video_features(
        self,
        record: ActorRecord,
        existing_payload: Mapping[str, Any],
        video: torch.Tensor,
        clip_tv_video: torch.Tensor,
        padded_video_frames: int,
        video_encoding: Mapping[str, Any],
    ) -> None:
        """只替换视频字段，原样保留 actor 缓存中的文本和图片张量。"""

        existing_features = existing_payload.get("features")
        if not isinstance(existing_features, Mapping):
            raise ValueError(f"actor {record.actor_id} 的缓存缺少 features 映射")
        payload = dict(existing_payload)
        features = dict(existing_features)
        features["video"] = video.detach().cpu().to(torch.float16)
        features["clip_tv_video"] = clip_tv_video.detach().cpu().to(torch.float16)
        payload.update(
            {
                "format": self.expected_format,
                "actor_id": record.actor_id,
                "platform": record.platform,
                "input_signature": actor_input_signature(record),
                "videos": int(video.shape[0]),
                "padded_video_frames": int(padded_video_frames),
                "features": features,
                "video_encoding": dict(video_encoding),
            }
        )
        self.actor_dir.mkdir(parents=True, exist_ok=True)
        output = self.actor_path(record.actor_id)
        temporary = output.with_suffix(output.suffix + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(output)

    def _validate_payload(
        self,
        record: ActorRecord,
        payload: object,
        dimensions: Mapping[str, Any] | None = None,
        verify_integrity: bool = True,
    ) -> str | None:
        if not isinstance(payload, Mapping):
            return "缓存顶层不是映射"
        if self.expected_format is not None and payload.get("format") != self.expected_format:
            return f"格式不匹配: {payload.get('format')!r}"
        if payload.get("actor_id") != record.actor_id:
            return f"actor_id 不匹配: {payload.get('actor_id')!r}"
        if payload.get("platform", record.platform) != record.platform:
            return f"platform 不匹配: {payload.get('platform')!r}"
        cached_signature = payload.get("input_signature")
        if (
            verify_integrity
            and cached_signature is not None
            and cached_signature != actor_input_signature(record)
        ):
            return "输入文本或媒体已变化"
        if int(payload.get("text_units", -1)) != len(record.text_units):
            return "texts 数量已变化"
        features = payload.get("features")
        if not isinstance(features, Mapping):
            return "缺少 features 映射"
        missing = [key for key in FEATURE_KEYS if key not in features]
        if missing:
            return f"缺少特征字段: {missing}"
        for key in FEATURE_KEYS:
            value = features[key]
            if not isinstance(value, torch.Tensor) or value.ndim != 2:
                return f"特征 {key} 不是二维 Tensor"
            if verify_integrity and not bool(torch.isfinite(value).all()):
                return f"特征 {key} 包含 NaN 或 Inf"
        text_count = len(record.text_units)
        if any(features[key].shape[0] != text_count for key in ("text", "clip_ti_text", "clip_tv_text")):
            return "文本特征数量与 texts 不一致"
        image_count = int(payload.get("images", -1))
        if image_count < 0:
            return "缺少图片特征数量"
        if any(features[key].shape[0] != image_count for key in ("image", "clip_ti_image")):
            return "图片特征数量不一致"
        video_count = int(payload.get("videos", -1))
        if video_count < 0 or any(
            features[key].shape[0] != video_count for key in ("video", "clip_tv_video")
        ):
            return "视频特征数量不一致"
        if dimensions is not None:
            expected_dimensions = {
                "text": dimensions.get("text"),
                "image": dimensions.get("image"),
                "video": dimensions.get("video"),
                "clip_ti_text": dimensions.get("clip_text_image"),
                "clip_ti_image": dimensions.get("clip_text_image"),
                "clip_tv_text": dimensions.get("clip_text_video"),
                "clip_tv_video": dimensions.get("clip_text_video"),
            }
            for key, expected in expected_dimensions.items():
                if expected is None or features[key].shape[1] != int(expected):
                    return f"特征 {key} 维度不匹配"
        return None

    def validate_actor(
        self,
        record: ActorRecord,
        dimensions: Mapping[str, Any] | None = None,
    ) -> tuple[bool, str]:
        path = self.actor_path(record.actor_id)
        if not path.is_file():
            return False, "缓存文件不存在"
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
            reason = self._validate_payload(record, payload, dimensions)
        except (OSError, RuntimeError, TypeError, ValueError, KeyError) as exc:
            return False, f"缓存无法读取: {exc}"
        return reason is None, reason or "ok"

    def read_actor(self, record: ActorRecord, device: torch.device) -> dict[str, Any]:
        path = self.actor_path(record.actor_id)
        if not path.is_file():
            raise FileNotFoundError(f"缺少 actor 特征缓存: {path}。请先运行 scripts/encode_features.py")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        reason = self._validate_payload(record, payload, verify_integrity=False)
        if reason is not None:
            raise ValueError(f"actor 特征缓存无效: {path}（{reason}）。请运行 scripts/encode_features.py")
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
        temporary = self.metadata_path.with_suffix(self.metadata_path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(dict(metadata), handle, ensure_ascii=False, indent=2)
        temporary.replace(self.metadata_path)

    def read_metadata(self, allow_incomplete: bool = False) -> dict[str, Any]:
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
        if loaded.get("complete") is False and not allow_incomplete:
            raise ValueError(
                f"特征缓存尚未完成: {self.metadata_path}。请继续运行 scripts/encode_features.py"
            )
        return loaded
