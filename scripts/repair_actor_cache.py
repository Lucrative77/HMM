#!/usr/bin/env python
"""修复缓存的损坏 actor 文件：对指定 actor 重编码全部模态特征并写回。

背景：FeatureCacheStore.write_actor 直接 torch.save 到最终路径（非原子写），
进程中断会留下 zip 头完整但缺数据段的损坏文件（torch.load 报
"PytorchStreamReader failed locating file data.pkl"）。损坏文件丢的是
全部模态特征（text/image/video/clip），不能只靠 reencode_text.py 修补。

用法（GPU 节点内，登录节点内存不够）：
    python scripts/repair_actor_cache.py --config 'configs/xlm-r&m-clip.yaml' \
        --actor-ids douban_0914
"""

from __future__ import annotations

import argparse
import logging
from copy import deepcopy
from pathlib import Path

import torch
from tqdm import tqdm

from utils.config import load_config, load_model_paths
from data.actor_dataset import load_actor_repository
from features.cache import FEATURE_KEYS, FeatureCacheStore
from models.hmm import HMMSemanticEncoder
from utils.reproducibility import seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="对指定 actor 重编码全部模态特征并写回缓存")
    parser.add_argument("--config", required=True)
    parser.add_argument("--actor-ids", nargs="+", required=True, help="要修复的 actor_id 列表")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dataset-root", default="../Dataset")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    config = load_config(args.config, dataset_root=args.dataset_root)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("修复请求 CUDA，但当前进程看不到 GPU")
    device = torch.device(args.device)
    seed_everything(int(config["seed"]), bool(config["runtime"].get("deterministic", True)))

    cache_dir = Path(config["features"]["cache_dir"]).expanduser().resolve()
    store = FeatureCacheStore(cache_dir, expected_format=str(config["features"]["format"]))
    metadata = store.read_metadata()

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
        frozen_sections = ("bert", "resnet", "vivit", "clip_text_image", "clip_text_video")
    for section_name in frozen_sections:
        section = encode_config["models"].get(section_name)
        if isinstance(section, dict):
            section["trainable"] = False
            section["gradient_checkpointing"] = False
    model_paths = load_model_paths(encode_config)
    actors = load_actor_repository(encode_config, verify_images=False)
    encoder = HMMSemanticEncoder(encode_config, model_paths).to(device)
    encoder.eval()

    missing = [actor_id for actor_id in args.actor_ids if actor_id not in actors]
    if missing:
        raise SystemExit(f"以下 actor 不在数据集中: {missing}")

    with torch.no_grad():
        for actor_id in tqdm(args.actor_ids, desc="re-encoding damaged actors"):
            record = actors[actor_id]
            raw = encoder._encode_raw(record)
            features = {
                key: getattr(raw, key) for key in FEATURE_KEYS
            }
            store.write_actor(
                record,
                features,
                {"padded_video_frames": raw.padded_video_frames},
            )
            verify = store.read_actor(record, device)
            for key in FEATURE_KEYS:
                cached_value = verify["features"][key]
                encoded_value = raw.__dict__[key]
                if cached_value.shape != tuple(encoded_value.shape):
                    raise RuntimeError(
                        f"actor={actor_id} 特征 {key} 写回后形状不一致: "
                        f"缓存 {tuple(cached_value.shape)} vs 编码 {tuple(encoded_value.shape)}"
                    )
            logging.info("actor=%s 已重编码并验证写回 (text=%d image=%d video=%d)",
                         actor_id,
                         raw.text.shape[0], raw.image.shape[0], raw.video.shape[0])

    logging.info("修复完成。缓存 %s 的 text 维度仍为 metadata 记录值 %d（reencode_text.py 会按需覆盖 text 字段）",
                 cache_dir, metadata["dimensions"]["text"])


if __name__ == "__main__":
    main()
