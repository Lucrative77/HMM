#!/usr/bin/env python
from __future__ import annotations

import argparse
import logging
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

import torch
from tqdm import tqdm

from utils.config import apply_path_overrides, load_config, load_model_paths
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
    parser.add_argument("--force", action="store_true", help="忽略现有缓存，重新编码全部 actor")
    return parser.parse_args()


def require_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("离线编码请求 CUDA，但当前进程看不到 GPU")
    return torch.device(requested)


def _encoding_contract(config: Mapping[str, Any], model_keys: tuple[str, ...]) -> dict[str, Any]:
    relevant_model_fields = (
        "identifier",
        "architecture",
        "weights",
        "path",
        "pooling",
        "max_length",
        "window_stride",
        "text_window_stride",
    )
    return {
        "format": str(config["features"]["format"]),
        "mode": str(config["project"]["mode"]),
        "models": {
            key: {
                field: config["models"][key][field]
                for field in relevant_model_fields
                if field in config["models"][key]
            }
            for key in model_keys
        },
        "video_padding": str(config["preprocessing"].get("video_padding", "last")),
        "video_input_unit": "video_path",
    }


def _metadata_is_compatible(
    metadata: Mapping[str, Any],
    cache_format: str,
    contract: Mapping[str, Any],
) -> bool:
    if metadata.get("format") != cache_format:
        return False
    existing_contract = metadata.get("encoding_contract")
    return existing_contract is None or existing_contract == contract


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
    actors = load_actor_repository(encode_config, verify_images=bool(args.verify_images))
    cache_format = str(config["features"].get("format", "hmm_raw_modal_features_v1"))
    store = FeatureCacheStore(cache_dir, expected_format=cache_format)
    contract = _encoding_contract(config, frozen_sections)

    existing_metadata: dict[str, Any] | None = None
    if store.metadata_path.is_file() and not args.force:
        try:
            existing_metadata = store.read_metadata(allow_incomplete=True)
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                "现有特征缓存 metadata 无法兼容，已拒绝自动重新编码和覆盖。"
                "请先核对配置；确认需要全量重编码时才显式增加 --force。"
            ) from exc
    elif not args.force and store.actor_dir.is_dir() and any(store.actor_dir.glob("*.pt")):
        raise RuntimeError(
            "检测到已有 actor 特征文件但缺少 metadata.json，已拒绝自动重新编码和覆盖。"
            "请恢复对应 metadata；确认需要全量重编码时才显式增加 --force。"
        )

    reusable_ids: set[str] = set()
    invalid_reasons: Counter[str] = Counter()
    metadata_compatible = bool(
        existing_metadata is not None
        and _metadata_is_compatible(existing_metadata, cache_format, contract)
    )
    if metadata_compatible and existing_metadata is not None:
        dimensions = existing_metadata.get("dimensions")
        if not isinstance(dimensions, Mapping):
            raise RuntimeError(
                "现有特征缓存 metadata 缺少 dimensions，已拒绝自动重新编码。"
                "确认需要全量重编码时才显式增加 --force。"
            )
        else:
            for actor_id in tqdm(actors.ids(), desc="checking feature cache"):
                valid, reason = store.validate_actor(actors[actor_id], dimensions)
                if valid:
                    reusable_ids.add(actor_id)
                else:
                    invalid_reasons[reason] += 1

    if metadata_compatible and len(reusable_ids) == len(actors):
        assert existing_metadata is not None
        existing_metadata["actor_count"] = len(actors)
        existing_metadata["complete"] = True
        existing_metadata["encoding_contract"] = contract
        store.write_metadata(existing_metadata)
        logging.info("特征缓存完整且兼容，跳过编码: %s（actors=%d）", cache_dir, len(actors))
        return

    if existing_metadata is not None and not args.force and not metadata_compatible:
        raise RuntimeError(
            "现有特征缓存与当前模型或编码配置不兼容，已拒绝自动重新编码和覆盖。"
            "请使用生成该缓存的原配置；确认需要全量重编码时才显式增加 --force。"
        )
    if existing_metadata is not None and not args.force and not reusable_ids:
        raise RuntimeError(
            "已有缓存中没有任何 actor 通过兼容性校验，已拒绝自动全量重新编码和覆盖。"
            "请检查日志中的缓存格式与数据版本；确认需要全量重编码时才显式增加 --force。"
        )

    if args.force:
        logging.info("--force 已启用，将重新编码全部 %d 个 actor", len(actors))
    elif not metadata_compatible:
        logging.info("特征缓存缺失或不兼容，将重新编码全部 %d 个 actor", len(actors))
    else:
        logging.info(
            "复用 %d 个已有 actor 缓存，仅编码 %d 个缺失或损坏项；原因=%s",
            len(reusable_ids),
            len(actors) - len(reusable_ids),
            dict(invalid_reasons),
        )

    seed_everything(int(config["seed"]), bool(config["runtime"].get("deterministic", True)))
    device = require_device(args.device)
    model_paths = load_model_paths(encode_config)
    encoder = HMMSemanticEncoder(encode_config, model_paths).to(device)
    encoder.eval()
    dimensions = {
        "text": int(encoder.text_encoder.output_dim),
        "image": int(encoder.image_encoder.output_dim),
        "video": int(encoder.video_encoder.output_dim),
        "clip_text_image": int(encoder.clip_text_image.output_dim),
        "clip_text_video": int(encoder.clip_text_video.output_dim),
    }
    if reusable_ids and existing_metadata is not None:
        if existing_metadata.get("dimensions") != dimensions:
            raise RuntimeError(
                "已有缓存的特征维度与当前模型不一致，已拒绝自动重新编码和覆盖。"
                "确认需要全量重编码时才显式增加 --force。"
            )

    metadata = {
        "format": cache_format,
        "config": str(Path(args.config).expanduser().resolve()),
        "dataset_root": config["project"]["data_root"],
        "actor_count": len(actors),
        "complete": False,
        "encoding_contract": contract,
        "dimensions": dimensions,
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
        "video_encoding": {
            "layout": "<video_id>/clip_XXX/frame_XXX.jpg",
            "input_unit": "video_path",
            "clip_handling": "flatten_in_natural_order",
            "model_frames_per_video": int(encoder.video_encoder.required_frames),
            "padding": str(encode_config["preprocessing"].get("video_padding", "last")),
        },
        "environment": capture_environment(),
    }
    store.write_metadata(metadata)

    pending_ids = [actor_id for actor_id in actors.ids() if actor_id not in reusable_ids]
    with torch.no_grad():
        for actor_id in tqdm(pending_ids, desc="encoding missing actors"):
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
    metadata["complete"] = True
    store.write_metadata(metadata)
    logging.info("特征缓存完成: %s", cache_dir)


if __name__ == "__main__":
    main()
