#!/usr/bin/env python
"""诊断 HMM 评分的根因：内积 vs 余弦。

用已训练好的 best_model checkpoint 重新编码 val/test 并打分，对比两种 logit：
1. 内积 logit = (a * b).sum()
2. 余弦 logit = cos(a, b)             —— 当前训练使用，评估时经 sigmoid 转为概率

同时报告分数分布（均值/标准差/范围），验证"范数膨胀导致分数尺度爆炸"的假设。

用法（GPU 节点）：
    python scripts/diagnose_scoring.py \
        --config 'configs/douban-imdb/xlm-r&m-clip.yaml' \
        --checkpoint 'outputs/douban-imdb/xlm-r&m-clip/checkpoint/best_model.pt'
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch

from utils.config import load_config, load_model_paths
from data.actor_dataset import load_actor_repository
from data.graph_loader import load_graphs
from data.pair_dataset import load_pair_splits
from data.validators import pair_split_fingerprints
from evaluation.binary_metrics import compute_binary_metrics
from evaluation.evaluator import encode_actor_cache
from evaluation.threshold import select_validation_threshold
from models.hmm import HMMModel
from training.checkpoint import load_checkpoint
from training.node2vec import train_or_load_node2vec

logging.basicConfig(level=logging.WARNING)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset-root")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("需要 GPU（actor 编码显存占用大）")

    config = load_config(args.config, dataset_root=args.dataset_root)
    config["runtime"]["device"] = "cuda"
    config["runtime"]["require_cuda"] = False

    print("加载 actor 仓库 ...")
    actors = load_actor_repository(config, verify_images=False)
    source_platform = config["project"]["source_platform"]
    target_platform = config["project"]["target_platform"]
    splits = load_pair_splits(config, actors.ids(source_platform), actors.ids(target_platform))
    graphs = load_graphs(config, actors)

    print("准备 node2vec ...")
    output_root = Path(config["paths"]["node2vec_dir"])
    parameters = config["graph"]["node2vec"]
    for platform, graph in graphs.items():
        train_or_load_node2vec(
            graph,
            output_root / f"{platform}.npz",
            parameters,
            int(config["seed"]),
            bool(config["graph"].get("use_edge_weight", False)),
        )

    model_paths = load_model_paths(config)
    model = HMMModel(config, model_paths, graphs).to(device)
    print(f"加载 checkpoint: {args.checkpoint}")
    load_checkpoint(
        args.checkpoint,
        model,
        expected_metadata={
            "dataset_name": str(config["project"]["dataset_name"]),
            "experiment_name": str(config["project"]["experiment_name"]),
            "model_mode": str(config["project"]["mode"]),
            "feature_cache_format": str(config["features"]["format"]),
            "pair_split_fingerprints": pair_split_fingerprints(splits),
            "model_selection": "min_validation_bce",
            "threshold_selection": "max_accuracy_then_f1_closest_0.5_then_smaller",
        },
    )
    model.eval()

    actor_batch_size = int(config["evaluation"]["actor_batch_size"])
    validation_thresholds: dict[str, float] = {}
    for split_name in ("validation", "test"):
        pairs = splits[split_name]
        ids = [actor_id for pair in pairs for actor_id in (pair.source_id, pair.target_id)]
        print(f"[{split_name}] 编码 {len(set(ids))} 个 actor ...")
        cache = encode_actor_cache(model, actors, ids, actor_batch_size)
        labels = np.asarray([p.label for p in pairs], dtype=np.int64)

        embeddings = torch.stack([cache[p.source_id] for p in pairs])
        targets = torch.stack([cache[p.target_id] for p in pairs])
        inner = (embeddings * targets).sum(dim=-1).numpy()
        emb_n = torch.nn.functional.normalize(embeddings, dim=-1)
        tgt_n = torch.nn.functional.normalize(targets, dim=-1)
        cosine = (emb_n * tgt_n).sum(dim=-1).numpy()
        norms = embeddings.norm(dim=-1).numpy()
        print(f"    嵌入范数: 源 {norms[:300].mean():.2f}±{norms[:300].std():.2f}  "
              f"目标 {norms[300:].mean():.2f}±{norms[300:].std():.2f}")

        for name, scores in (("内积", inner), ("余弦", cosine)):
            pos = scores[labels == 1]
            neg = scores[labels == 0]
            probabilities = torch.sigmoid(torch.from_numpy(scores)).numpy()
            if split_name == "validation":
                selection = select_validation_threshold(
                    labels.tolist(),
                    probabilities.tolist(),
                    criterion="max_accuracy_then_f1",
                )
                validation_thresholds[name] = selection.threshold
                threshold = selection.threshold
                metrics = selection.metrics
            else:
                threshold = validation_thresholds[name]
                metrics = compute_binary_metrics(labels, probabilities, threshold)
            print(f"    [{name}] pos {pos.mean():+.3f}±{pos.std():.2f} "
                  f"neg {neg.mean():+.3f}±{neg.std():.2f} | 阈值 {threshold:+.3f} | "
                  f"F1={metrics.f1:.4f} Acc={metrics.accuracy:.4f} "
                  f"P={metrics.precision:.4f} R={metrics.recall:.4f}")


if __name__ == "__main__":
    main()
