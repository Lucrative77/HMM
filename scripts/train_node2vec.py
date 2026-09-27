#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

from utils.config import load_config
from data.actor_dataset import load_actor_repository
from data.graph_loader import load_graphs
from utils.reproducibility import seed_everything
from training.node2vec import train_or_load_node2vec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="分别训练配置中两个平台的 Node2Vec")
    parser.add_argument("--config", default="configs/douban-imdb/bert&clip.yaml")
    parser.add_argument("--dataset-root")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config, dataset_root=args.dataset_root)
    seed_everything(config["seed"], config["runtime"].get("deterministic", True))
    actors = load_actor_repository(config, verify_images=False)
    graphs = load_graphs(config, actors)
    output_root = Path(config["paths"]["node2vec_dir"])
    parameters = config["graph"]["node2vec"]
    for platform, graph in graphs.items():
        path = train_or_load_node2vec(
            graph,
            output_root / f"{platform}.npz",
            parameters,
            int(config["seed"]),
            bool(config["graph"].get("use_edge_weight", False)),
            force=args.force,
        )
        print(f"{platform} Node2Vec：{path}")


if __name__ == "__main__":
    main()
