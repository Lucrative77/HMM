#!/usr/bin/env python
"""只重编码 actor 缓存中的完整视频特征，复用文本和图片相关特征。"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Mapping

import torch
from tqdm import tqdm

from utils.config import load_config, load_model_paths
from data.actor_dataset import ActorRecord, load_actor_repository
from features.cache import FeatureCacheStore
from models.clip_fusion import CLIPFusionEncoder
from models.video_encoder import VideoEncoder
from utils.reproducibility import seed_everything

VIDEO_ENCODING_VERSION = "whole_video_v5"
PRESERVED_FEATURE_KEYS = (
    "text",
    "image",
    "clip_ti_text",
    "clip_ti_image",
    "clip_tv_text",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="仅重编码完整视频的 ViViT 与 CLIP 特征，复用文本和图片缓存"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset-root")
    parser.add_argument("--cache-dir")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--force",
        action="store_true",
        help="包括已经完成 whole_video_v5 编码的 actor 也重新编码",
    )
    return parser.parse_args()


def compatible_formats(expected_format: str) -> set[str]:
    formats = {expected_format}
    if "_v5_" in expected_format:
        formats.add(expected_format.replace("_v5_", "_v6_clip_segments_", 1))
    return formats


def video_contract(config: Mapping[str, Any]) -> dict[str, Any]:
    models = config["models"]
    return {
        "version": VIDEO_ENCODING_VERSION,
        "input_unit": "video_path",
        "clip_handling": "flatten_in_natural_order",
        "padding": str(config["preprocessing"].get("video_padding", "last")),
        "vivit": str(models["vivit"].get("identifier", models["vivit"]["path"])),
        "clip_visual": str(
            models["clip_text_video"].get("identifier", models["clip_text_video"]["path"])
        ),
    }


def validate_preserved_payload(
    payload: object,
    record: ActorRecord,
    accepted_formats: set[str],
) -> str | None:
    if not isinstance(payload, Mapping):
        return "缓存顶层不是映射"
    if payload.get("format") not in accepted_formats:
        return f"缓存格式不受支持: {payload.get('format')!r}"
    if payload.get("actor_id") != record.actor_id:
        return f"actor_id 不匹配: {payload.get('actor_id')!r}"
    if payload.get("platform", record.platform) != record.platform:
        return f"platform 不匹配: {payload.get('platform')!r}"
    features = payload.get("features")
    if not isinstance(features, Mapping):
        return "缺少 features 映射"
    missing = [key for key in PRESERVED_FEATURE_KEYS if key not in features]
    if missing:
        return f"缺少需要复用的文本或图片特征: {missing}"
    for key in PRESERVED_FEATURE_KEYS:
        value = features[key]
        if not isinstance(value, torch.Tensor) or value.ndim != 2:
            return f"特征 {key} 不是二维 Tensor"
        if not bool(torch.isfinite(value).all()):
            return f"特征 {key} 包含 NaN 或 Inf"
    text_count = len(record.text_units)
    if any(features[key].shape[0] != text_count for key in ("text", "clip_ti_text", "clip_tv_text")):
        return "缓存文本特征数量与当前 texts 不一致"
    image_count = int(payload.get("images", -1))
    if image_count < 0 or any(
        features[key].shape[0] != image_count for key in ("image", "clip_ti_image")
    ):
        return "缓存图片特征数量不一致"
    return None


def is_completed_video_payload(
    payload: Mapping[str, Any],
    expected_format: str,
    contract: Mapping[str, Any],
) -> bool:
    if payload.get("format") != expected_format or payload.get("video_encoding") != contract:
        return False
    features = payload.get("features")
    if not isinstance(features, Mapping):
        return False
    video = features.get("video")
    clip_video = features.get("clip_tv_video")
    return bool(
        isinstance(video, torch.Tensor)
        and video.ndim == 2
        and isinstance(clip_video, torch.Tensor)
        and clip_video.ndim == 2
        and video.shape[0] == clip_video.shape[0]
    )


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    config = load_config(args.config, dataset_root=args.dataset_root)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("视频重编码请求 CUDA，但当前进程看不到 GPU。请使用 sbatch 或 srun 申请 GPU")
    device = torch.device(args.device)
    seed_everything(int(config["seed"]), bool(config["runtime"].get("deterministic", True)))

    cache_dir = Path(args.cache_dir or config["features"]["cache_dir"]).expanduser().resolve()
    expected_cache_dir = Path(config["features"]["cache_dir"]).resolve()
    if cache_dir != expected_cache_dir:
        raise ValueError(f"特征缓存必须与配置一一对应: 期望 {expected_cache_dir}，实际 {cache_dir}")

    expected_format = str(config["features"]["format"])
    accepted_formats = compatible_formats(expected_format)
    read_store = FeatureCacheStore(cache_dir)
    metadata = read_store.read_metadata(allow_incomplete=True)
    if metadata.get("format") not in accepted_formats:
        raise RuntimeError(
            f"metadata 格式不受支持: {metadata.get('format')!r}；允许 {sorted(accepted_formats)}"
        )

    actors = load_actor_repository(config, verify_images=False)
    contract = video_contract(config)
    pending_ids: list[str] = []
    for actor_id in tqdm(actors.ids(), desc="checking reusable text/image cache"):
        record = actors[actor_id]
        path = read_store.actor_path(actor_id)
        if not path.is_file():
            raise FileNotFoundError(
                f"actor 缓存缺失，不能只重编码视频: {path}。请先运行完整 encode_features.py"
            )
        payload = torch.load(path, map_location="cpu", weights_only=False)
        reason = validate_preserved_payload(payload, record, accepted_formats)
        if reason is not None:
            raise RuntimeError(f"actor {actor_id} 的文本/图片缓存不可复用: {reason}")
        if args.force or not is_completed_video_payload(payload, expected_format, contract):
            pending_ids.append(actor_id)

    if pending_ids:
        model_paths = load_model_paths(config)
        models = config["models"]
        video_encoder = VideoEncoder(
            model_paths["vivit"]["path"],
            trainable=False,
            gradient_checkpointing=False,
            pooling=str(models["vivit"].get("pooling", "cls")),
        ).to(device)
        clip_video_encoder = CLIPFusionEncoder(
            model_paths["clip_text_video"]["path"],
            trainable=False,
            gradient_checkpointing=False,
            text_window_stride=int(models["clip_text_video"].get("text_window_stride", 64)),
        ).to(device)
        video_encoder.eval()
        clip_video_encoder.eval()
        write_store = FeatureCacheStore(cache_dir, expected_format=expected_format)
        video_batch_size = int(config["model"]["encoder_batch_size"]["video"])
        frame_batch_size = int(config["model"]["encoder_batch_size"]["clip_frame"])
        padding = str(config["preprocessing"].get("video_padding", "last"))

        with torch.no_grad():
            for actor_id in tqdm(pending_ids, desc="re-encoding whole videos"):
                record = actors[actor_id]
                payload = torch.load(
                    read_store.actor_path(actor_id), map_location="cpu", weights_only=False
                )
                videos = video_encoder.load_videos(list(record.video_paths), padding)
                video_features = video_encoder(videos, video_batch_size).cpu()
                clip_video_features = clip_video_encoder.encode_videos(
                    videos, frame_batch_size
                ).cpu()
                write_store.write_video_features(
                    record,
                    payload,
                    video_features,
                    clip_video_features,
                    sum(video.padded_frame_count for video in videos),
                    contract,
                )
        video_dim = int(video_encoder.output_dim)
        clip_video_dim = int(clip_video_encoder.output_dim)
    else:
        dimensions = metadata.get("dimensions")
        if not isinstance(dimensions, Mapping):
            raise RuntimeError("metadata 缺少 dimensions，无法确认已完成视频缓存的维度")
        video_dim = int(dimensions["video"])
        clip_video_dim = int(dimensions["clip_text_video"])
        write_store = FeatureCacheStore(cache_dir, expected_format=expected_format)
        logging.info("全部 actor 已是完整视频编码，跳过视频模型加载")

    dimensions = metadata.setdefault("dimensions", {})
    dimensions["video"] = video_dim
    dimensions["clip_text_video"] = clip_video_dim
    metadata["format"] = expected_format
    metadata["actor_count"] = len(actors)
    metadata["complete"] = True
    metadata["video_encoding"] = contract
    metadata.pop("video_segments", None)
    metadata.pop("encoding_contract", None)
    write_store.write_metadata(metadata)
    logging.info(
        "完整视频重编码完成: cache=%s updated=%d reused=%d",
        cache_dir,
        len(pending_ids),
        len(actors) - len(pending_ids),
    )


if __name__ == "__main__":
    main()
