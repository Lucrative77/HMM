#!/usr/bin/env python
"""用当前 HMM 文本缓存执行验证集选阈值、测试集评估。"""

from __future__ import annotations

import argparse

import torch

from data.actor_dataset import load_actor_repository
from data.pair_dataset import PairRecord, load_pair_splits
from evaluation.binary_metrics import compute_binary_metrics
from evaluation.threshold import select_validation_threshold
from features.cache import FeatureCacheStore
from utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--feature-key",
        choices=("text", "clip_ti_text", "clip_tv_text"),
        default="text",
    )
    return parser.parse_args()


def aggregate(vectors: torch.Tensor) -> torch.Tensor:
    if vectors.numel() == 0:
        raise ValueError("文本特征为空，无法执行文本单模态诊断")
    return torch.nn.functional.normalize(vectors.float().mean(dim=0), dim=0)


def score_pairs(
    features: dict[str, torch.Tensor],
    pairs: list[PairRecord],
) -> list[float]:
    return [
        float(torch.sigmoid((features[pair.source_id] * features[pair.target_id]).sum()).item())
        for pair in pairs
    ]


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("文本诊断要求在已申请的 GPU 节点运行")
    config = load_config(args.config)
    actors = load_actor_repository(config, verify_images=False)
    source = config["project"]["source_platform"]
    target = config["project"]["target_platform"]
    splits = load_pair_splits(config, actors.ids(source), actors.ids(target))
    store = FeatureCacheStore(
        config["features"]["cache_dir"],
        expected_format=str(config["features"]["format"]),
    )
    required_ids = {
        actor_id
        for split in ("validation", "test")
        for pair in splits[split]
        for actor_id in (pair.source_id, pair.target_id)
    }
    device = torch.device("cuda")
    features = {
        actor_id: aggregate(store.read_actor(actors[actor_id], device)["features"][args.feature_key])
        for actor_id in sorted(required_ids)
    }
    validation_scores = score_pairs(features, splits["validation"])
    selection = select_validation_threshold(
        [pair.label for pair in splits["validation"]],
        validation_scores,
        criterion=str(config["evaluation"].get("threshold_criterion", "max_accuracy_then_f1")),
    )
    test_scores = score_pairs(features, splits["test"])
    metrics = compute_binary_metrics(
        [pair.label for pair in splits["test"]],
        test_scores,
        selection.threshold,
    )
    print(
        f"dataset={config['project']['dataset_name']} feature={args.feature_key} "
        f"threshold={selection.threshold:.6f} test={metrics.to_dict()}"
    )


if __name__ == "__main__":
    main()
