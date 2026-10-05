#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

from utils.config import apply_path_overrides, load_config
from data.actor_dataset import load_actor_repository
from data.graph_loader import load_graphs
from data.pair_dataset import load_pair_splits
from data.validators import (
    assert_no_pair_leakage,
    build_integrity_report,
    build_schema_report,
    write_reports,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="检查 HMM 数据字段、媒体、图和账户对泄漏")
    parser.add_argument("--config", default="configs/douban-imdb/bert&clip.yaml")
    parser.add_argument("--dataset-root")
    parser.add_argument("--output-dir")
    parser.add_argument("--source-actors")
    parser.add_argument("--target-actors")
    parser.add_argument("--source-edges")
    parser.add_argument("--target-edges")
    parser.add_argument("--train-pairs")
    parser.add_argument("--val-pairs")
    parser.add_argument("--test-pairs")
    parser.add_argument("--skip-image-decode", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config, dataset_root=args.dataset_root)
    config = apply_path_overrides(
        config,
        {
            "source_actors": args.source_actors,
            "target_actors": args.target_actors,
            "source_edges": args.source_edges,
            "target_edges": args.target_edges,
            "train_pairs": args.train_pairs,
            "val_pairs": args.val_pairs,
            "test_pairs": args.test_pairs,
        },
    )
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else Path(config["project"]["output_root"]) / "preflight" / "results"
    )
    output_root = Path(config["project"]["output_root"]).resolve()
    try:
        output_dir.relative_to(output_root)
    except ValueError as exc:
        raise ValueError(f"检查报告必须写入当前实验输出目录 {output_root}: {output_dir}") from exc
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"开始只读检查数据，报告目录：{output_dir}", flush=True)
    if args.skip_image_decode:
        print("正在读取演员并核验媒体路径；已跳过逐张图片解码。", flush=True)
    else:
        print("正在读取演员并核验媒体路径；图片解码可能需要较长时间……", flush=True)
    actors = load_actor_repository(config, verify_images=not args.skip_image_decode)
    source = config["project"]["source_platform"]
    target = config["project"]["target_platform"]
    splits = load_pair_splits(config, actors.ids(source), actors.ids(target))
    graphs = load_graphs(config, actors)
    schema = build_schema_report(config)
    integrity = build_integrity_report(actors, graphs, splits)
    write_reports(schema, integrity, output_dir)
    assert_no_pair_leakage(splits)
    print(f"数据检查通过：{output_dir / 'data_integrity_report.json'}")


if __name__ == "__main__":
    main()
