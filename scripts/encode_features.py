#!/usr/bin/env python
from __future__ import annotations

import argparse
import logging
from copy import deepcopy
from pathlib import Path

import torch
from tqdm import tqdm

from utils.config import apply_path_overrides, load_config, load_model_paths, save_json
from data.actor_dataset import load_actor_repository
from features.cache import FeatureCacheStore
from models.hmm import HMMSemanticEncoder
from utils.reproducibility import capture_environment, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="离线编码 HMM 所有原始模态特征")
    parser.add_argument("--config", default="configs/douban-imdb/bert&clip.yaml")
    parser.add_argument("--dataset-root")
    parser.add_argument("--cache-dir")
    parser.add_argument("--source-actors")
    parser.add_argument("--target-actors")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--verify-images", action="store_true")
    return parser.parse_args()


def require_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("离线编码请求 CUDA，但当前进程看不到 GPU")
    return torch.device(requested)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    config = load_config(args.config, dataset_root=args.dataset_root)
    config = apply_path_overrides(
        config,
        {
            "source_actors": args.source_actors,
            "target_actors": args.target_actors,
            "source_edges": None,
            "target_edges": None,
            "train_pairs": None,
            "val_pairs": None,
            "test_pairs": None,
        },
    )
    if args.cache_dir:
        cache_dir = Path(args.cache_dir).expanduser().resolve()
    else:
        cache_dir = Path(config["features"]["cache_dir"]).expanduser().resolve()
    expected_cache_dir = Path(config["features"]["cache_dir"]).resolve()
    if cache_dir != expected_cache_dir:
        raise ValueError(
            f"特征缓存必须与配置一一对应: 期望 {expected_cache_dir}，实际 {cache_dir}"
        )
    seed_everything(int(config["seed"]), bool(config["runtime"].get("deterministic", True)))
    device = require_device(args.device)

    encode_config = deepcopy(config)
    encode_config.setdefault("features", {})["enabled"] = False
    mode = str(config["project"]["mode"])
    if mode in {"xlmr_mclip", "mbert_mclip"}:
        text_model_key = "xlmr" if mode == "xlmr_mclip" else "bert"
        frozen_sections = (
            text_model_key,
            "mclip",
            "resnet",
            "vivit",
            "clip_text_image",
            "clip_text_video",
        )
    else:
        text_model_key = "bert"
        frozen_sections = ("bert", "resnet", "vivit", "clip_text_image", "clip_text_video")
    for section_name in frozen_sections:
        section = encode_config["models"].get(section_name)
        if isinstance(section, dict):
            section["trainable"] = False
            section["gradient_checkpointing"] = False
    model_paths = load_model_paths(encode_config)
    actors = load_actor_repository(encode_config, verify_images=bool(args.verify_images))
    encoder = HMMSemanticEncoder(encode_config, model_paths).to(device)
    encoder.eval()
    cache_format = str(config["features"].get("format", "hmm_raw_modal_features_v1"))
    store = FeatureCacheStore(cache_dir, expected_format=cache_format)

    metadata = {
        "format": cache_format,
        "config": str(Path(args.config).expanduser().resolve()),
        "dataset_root": config["project"]["data_root"],
        "actor_count": len(actors),
        "dimensions": {
            "text": int(encoder.text_encoder.output_dim),
            "image": int(encoder.image_encoder.output_dim),
            "video": int(encoder.video_encoder.output_dim),
            "clip_text_image": int(encoder.clip_text_image.output_dim),
            "clip_text_video": int(encoder.clip_text_video.output_dim),
        },
        "pooling": {
            "text": str(
                encode_config["models"][text_model_key].get("pooling", "pooler_then_cls")
            ),
            "vivit": encoder.video_encoder.pooling_used,
        },
        "text_windowing": {
            "all_text_units": True,
            "aggregation": "mean",
            "text_single": {
                "max_length": encoder.text_encoder.max_length,
                "content_window_size": encoder.text_encoder.window_size,
                "stride": encoder.text_encoder.window_stride,
            },
            "clip_text_image": {
                "context_length": encoder.clip_text_image.context_length,
                "content_window_size": encoder.clip_text_image.text_window_size,
                "stride": encoder.clip_text_image.text_window_stride,
            },
            "clip_text_video": {
                "context_length": encoder.clip_text_video.context_length,
                "content_window_size": encoder.clip_text_video.text_window_size,
                "stride": encoder.clip_text_video.text_window_stride,
            },
        },
        "video_segments": {
            "layout": "<video_id>/clip_XXX/frame_XXX.jpg",
            "input_unit": "clip_XXX",
            "model_frames_per_segment": int(encoder.video_encoder.required_frames),
            "padding": str(encode_config["preprocessing"].get("video_padding", "last")),
        },
        "environment": capture_environment(),
    }
    store.write_metadata(metadata)
    save_json(metadata, cache_dir / "metadata.json")

    ids = actors.ids()
    with torch.no_grad():
        for actor_id in tqdm(ids, desc="encoding actors"):
            record = actors[actor_id]
            raw = encoder._encode_raw(record)
            store.write_actor(
                record,
                {
                    "text": raw.text,
                    "image": raw.image,
                    "video": raw.video,
                    "clip_ti_text": raw.clip_ti_text,
                    "clip_ti_image": raw.clip_ti_image,
                    "clip_tv_text": raw.clip_tv_text,
                    "clip_tv_video": raw.clip_tv_video,
                },
                {"padded_video_frames": raw.padded_video_frames},
            )
    logging.info("特征缓存完成: %s", cache_dir)


if __name__ == "__main__":
    main()
