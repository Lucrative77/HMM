#!/usr/bin/env python
from __future__ import annotations

import argparse
import logging
import shutil
from collections import Counter
from pathlib import Path

import torch

from utils.config import (
    apply_path_overrides,
    create_run_directory,
    load_config,
    load_model_paths,
    save_json,
    save_yaml,
    serializable_config,
)
from data.actor_dataset import load_actor_repository
from data.graph_loader import load_graphs
from data.pair_dataset import load_pair_splits
from data.validators import (
    assert_no_pair_leakage,
    build_integrity_report,
    build_schema_report,
    pair_split_fingerprints,
    write_reports,
)
from evaluation.evaluator import encode_actor_cache, evaluate_pairs, save_predictions, score_pairs
from evaluation.threshold import select_validation_threshold
from utils.logging_utils import configure_logging
from models.hmm import HMMModel
from utils.reproducibility import capture_environment, seed_everything
from training.node2vec import train_or_load_node2vec
from training.trainer import HMMTrainer
from training.checkpoint import save_selected_threshold


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练并只用验证集选择 HMM 二分类阈值")
    parser.add_argument("--config", default="configs/douban-imdb/bert&clip.yaml")
    parser.add_argument("--dataset-root")
    parser.add_argument("--output-root")
    parser.add_argument("--source-actors")
    parser.add_argument("--target-actors")
    parser.add_argument("--source-edges")
    parser.add_argument("--target-edges")
    parser.add_argument("--train-pairs")
    parser.add_argument("--val-pairs")
    parser.add_argument("--test-pairs")
    parser.add_argument("--run-id")
    parser.add_argument("--device", choices=("cuda", "cpu"))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    return parser.parse_args()


def require_device(config: dict) -> torch.device:
    requested = str(config["runtime"].get("device", "cuda"))
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "正式 HMM 训练要求 CUDA，但当前进程看不到 GPU。请先执行："
            "srun -N 1 -n 1 -c 6 -p batch --gres=gpu:1 --pty /bin/bash"
        )
    device = torch.device(requested if requested == "cpu" or torch.cuda.is_available() else "cpu")
    if config["runtime"].get("require_cuda", True) and device.type != "cuda":
        raise RuntimeError("配置要求 CUDA，禁止静默回退到 CPU")
    return device


def prepare_node2vec(config: dict, graphs: dict) -> None:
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


def _resolve_reusable_report_dir(config: dict) -> Path | None:
    configured = config["runtime"].get("reuse_data_reports_from")
    if configured in (None, ""):
        return None
    candidate = Path(str(configured)).expanduser()
    if not candidate.is_absolute():
        candidate = Path(config["_project_root"]) / candidate
    report_dir = candidate.resolve()
    if not report_dir.is_dir():
        raise FileNotFoundError(f"复用的数据报告目录不存在: {report_dir}")
    integrity_report = report_dir / "data_integrity_report.json"
    if not integrity_report.is_file():
        raise FileNotFoundError(f"复用目录缺少 data_integrity_report.json: {integrity_report}")
    return report_dir


def write_or_reuse_data_reports(config: dict, actors, graphs: dict, splits: dict, run_dir: Path, logger: logging.Logger) -> None:
    results_dir = run_dir / "results"
    reusable_report_dir = _resolve_reusable_report_dir(config)
    if reusable_report_dir is None:
        schema = build_schema_report(config)
        integrity = build_integrity_report(actors, graphs, splits)
        write_reports(schema, integrity, results_dir)
        return

    schema_source = reusable_report_dir / "data_schema_report.json"
    if schema_source.is_file():
        shutil.copy2(schema_source, results_dir / "data_schema_report.json")
    else:
        schema = build_schema_report(config)
        save_json(schema, results_dir / "data_schema_report.json")
    shutil.copy2(reusable_report_dir / "data_integrity_report.json", results_dir / "data_integrity_report.json")
    logger.info("reused_data_reports_from=%s", reusable_report_dir)


def final_evaluation(
    model: HMMModel,
    actors,
    validation_pairs,
    test_pairs,
    config: dict,
    run_dir: Path,
) -> dict:
    results_dir = run_dir / "results"
    actor_batch_size = int(config["evaluation"]["actor_batch_size"])
    validation_ids = [actor_id for pair in validation_pairs for actor_id in (pair.source_id, pair.target_id)]
    validation_cache = encode_actor_cache(model, actors, validation_ids, actor_batch_size)
    validation_probabilities = score_pairs(model, validation_pairs, validation_cache)
    criterion = str(config["evaluation"].get("threshold_criterion", "max_accuracy_then_f1"))
    selection = select_validation_threshold(
        [pair.label for pair in validation_pairs], validation_probabilities, criterion=criterion
    )
    threshold = float(selection.threshold)
    best_checkpoint = run_dir / "checkpoint" / "best_model.pt"
    save_selected_threshold(
        best_checkpoint,
        threshold,
        selection.metrics.to_dict(),
        criterion,
    )
    save_json(
        {
            "selection_split": "validation",
            "criterion": criterion,
            "threshold": threshold,
            "validation_metrics": selection.metrics.to_dict(),
        },
        results_dir / "threshold.json",
    )
    save_predictions(
        results_dir / "val_predictions.csv",
        validation_pairs,
        validation_probabilities,
        threshold,
    )

    test_ids = [actor_id for pair in test_pairs for actor_id in (pair.source_id, pair.target_id)]
    test_cache = encode_actor_cache(model, actors, test_ids, actor_batch_size)
    test_probabilities = score_pairs(model, test_pairs, test_cache)
    result = evaluate_pairs(test_pairs, test_probabilities, threshold)
    save_predictions(
        results_dir / "test_predictions.csv", test_pairs, test_probabilities, threshold
    )
    metrics = {
        "dataset": config["project"]["dataset_name"],
        "model": config["project"]["model_label"],
        "mode": config["project"]["mode"],
        "positive_label": 1,
        "threshold": threshold,
        **result.metrics.to_dict(),
    }
    save_json(metrics, results_dir / "test_metrics.json")
    print(
        "HMM测试集结果："
        f"Accuracy为{metrics['accuracy'] * 100:.2f}%，"
        f"Precision为{metrics['precision'] * 100:.2f}%，"
        f"Recall为{metrics['recall'] * 100:.2f}%，"
        f"F1为{metrics['f1'] * 100:.2f}%。"
    )
    return metrics


def main() -> None:
    args = parse_args()
    config = load_config(args.config, dataset_root=args.dataset_root, output_root=args.output_root)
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
    if args.device is not None:
        config["runtime"]["device"] = args.device
    if args.epochs is not None:
        if args.epochs <= 0:
            raise ValueError("--epochs 必须为正整数")
        config["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        if args.batch_size <= 0:
            raise ValueError("--batch-size 必须为正整数")
        config["training"]["batch_size"] = args.batch_size
    seed_everything(int(config["seed"]), bool(config["runtime"].get("deterministic", True)))
    device = require_device(config)
    run_dir = create_run_directory(config, args.run_id)
    logger = configure_logging(run_dir / "logs" / "train.log")
    save_yaml(serializable_config(config), run_dir / "resolved_config.yaml")
    environment = capture_environment()
    save_json(environment, run_dir / "environment.json")
    logger.info("run_dir=%s device=%s environment=%s", run_dir, device, environment)

    verify_images = bool(config["runtime"].get("verify_images_during_training", True))
    actors = load_actor_repository(config, verify_images=verify_images)
    source_platform = config["project"]["source_platform"]
    target_platform = config["project"]["target_platform"]
    splits = load_pair_splits(config, actors.ids(source_platform), actors.ids(target_platform))
    config["_pair_split_fingerprints"] = pair_split_fingerprints(splits)
    graphs = load_graphs(config, actors)
    write_or_reuse_data_reports(config, actors, graphs, splits, run_dir, logger)
    assert_no_pair_leakage(splits)
    prepare_node2vec(config, graphs)

    model_paths = load_model_paths(config)
    model = HMMModel(config, model_paths, graphs)
    logger.info("model_paths=%s", model_paths)
    logger.info("encoder_trainability=%s", model.freeze_report())
    logger.info("node2vec=%s", config["graph"]["node2vec"])
    logger.info("lambda_adv=%s", config["training"]["lambda_adv"])
    logger.info(
        "pair_counts=%s",
        {
            name: dict(Counter(pair.label for pair in records))
            for name, records in splits.items()
        },
    )
    positive_total = sum(
        sum(pair.label == 1 for pair in records) for records in splits.values()
    )
    logger.info(
        "positive_split_ratios=%s pair_split_fingerprints=%s",
        {
            name: (
                sum(pair.label == 1 for pair in records) / positive_total
                if positive_total
                else 0.0
            )
            for name, records in splits.items()
        },
        config["_pair_split_fingerprints"],
    )
    trainer = HMMTrainer(
        model,
        actors,
        splits["train"],
        splits["validation"],
        config,
        run_dir,
        device,
    )
    training_result = trainer.fit()
    logger.info("training_result=%s", training_result)
    if model.semantic_encoder.feature_cache_enabled:
        logger.info("semantic_features=offline_cache cache_dir=%s", config["features"]["cache_dir"])
    else:
        logger.info(
            "pooling bert=%s vivit=%s",
            model.semantic_encoder.text_encoder.pooling_used,
            model.semantic_encoder.video_encoder.pooling_used,
        )
    metrics = final_evaluation(
        model,
        actors,
        splits["validation"],
        splits["test"],
        config,
        run_dir,
    )
    logger.info("test_metrics=%s", metrics)
    print(f"输出目录：{run_dir}")


if __name__ == "__main__":
    main()
