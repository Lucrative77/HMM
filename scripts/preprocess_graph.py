#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

from utils.config import load_config
from data.actor_dataset import load_actor_repository
from data.graph_loader import load_graphs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成平台隔离图结构摘要")
    parser.add_argument("--config", default="configs/douban-imdb/bert&clip.yaml")
    parser.add_argument("--dataset-root")
    parser.add_argument("--output", default="outputs/graph_report.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config, dataset_root=args.dataset_root)
    actors = load_actor_repository(config, verify_images=False)
    graphs = load_graphs(config, actors)
    report = {
        platform: {
            "nodes": len(graph.node_ids),
            "actor_nodes": len(graph.actor_node_ids),
            "external_nodes": len(graph.external_nodes),
            "directed_edges": graph.edge_count,
            "isolated_actor_nodes": graph.isolated_actor_count,
            "unknown_centers": graph.unknown_centers,
            "unknown_id_neighbors": graph.unknown_id_neighbors,
        }
        for platform, graph in graphs.items()
    }
    output = Path(args.output).expanduser().resolve()
    project_root = Path(config["_project_root"])
    output.relative_to(project_root)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(f"图预处理报告：{output}")


if __name__ == "__main__":
    main()
