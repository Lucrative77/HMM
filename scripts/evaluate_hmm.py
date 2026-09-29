#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from utils.config import apply_path_overrides, load_config, load_model_paths, save_json
from data.actor_dataset import load_actor_repository
from data.graph_loader import load_graphs
from data.pair_dataset import load_pair_splits
from data.validators import pair_split_fingerprints
from evaluation.evaluator import encode_actor_cache, evaluate_pairs, save_predictions, score_pairs
from evaluation.threshold import select_validation_threshold
from models.hmm import HMMModel
from utils.reproducibility import seed_everything
from training.checkpoint import load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用最佳 checkpoint 单独执行一次验证阈值与测试评估")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset-root")
    parser.add_argument("--val-pairs")
    parser.add_argument("--test-pairs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config, dataset_root=args.dataset_root)
    config = apply_path_overrides(
        config, {"val_pairs": args.val_pairs, "test_pairs": args.test_pairs}
    )
    if not torch.cuda.is_available():
        raise RuntimeError("评估要求 GPU；请先通过指定 srun 命令申请 GPU")
    seed_everything(int(config["seed"]), bool(config["runtime"].get("deterministic", True)))
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    configured_output_root = Path(config["project"]["output_root"]).resolve()
    try:
        checkpoint.relative_to(configured_output_root)
    except ValueError as exc:
        raise ValueError(
            f"checkpoint 必须位于当前实验输出目录 {configured_output_root}: {checkpoint}"
        ) from exc
    run_dir = checkpoint.parent.parent if checkpoint.parent.name == "checkpoint" else checkpoint.parent
    results_dir = run_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    if (results_dir / "test_metrics.json").exists():
        raise RuntimeError(
            f"{results_dir / 'test_metrics.json'} 已存在。为避免重复查看测试集，默认拒绝再次评估。"
        )
    verify_images = bool(config["runtime"].get("verify_images_during_training", True))
    actors = load_actor_repository(config, verify_images=verify_images)
    source = config["project"]["source_platform"]
    target = config["project"]["target_platform"]
    splits = load_pair_splits(config, actors.ids(source), actors.ids(target))
    fingerprints = pair_split_fingerprints(splits)
    graphs = load_graphs(config, actors)
    model = HMMModel(config, load_model_paths(config), graphs).cuda()
    load_checkpoint(
        checkpoint,
        model,
        expected_metadata={
            "dataset_name": str(config["project"]["dataset_name"]),
            "experiment_name": str(config["project"]["experiment_name"]),
            "model_mode": str(config["project"]["mode"]),
            "feature_cache_format": str(config["features"]["format"]),
            "pair_split_fingerprints": fingerprints,
        },
    )
    batch_size = int(config["evaluation"]["actor_batch_size"])

    validation_ids = [actor_id for pair in splits["validation"] for actor_id in (pair.source_id, pair.target_id)]
    validation_cache = encode_actor_cache(model, actors, validation_ids, batch_size)
    validation_scores = score_pairs(model, splits["validation"], validation_cache)
    criterion = str(config["evaluation"].get("threshold_criterion", "max_f1_then_accuracy"))
    selection = select_validation_threshold(
        [pair.label for pair in splits["validation"]], validation_scores, criterion=criterion
    )
    threshold = float(selection.threshold)
    save_json(
        {
            "selection_split": "validation",
            "criterion": criterion,
            "threshold": threshold,
        },
        results_dir / "threshold.json",
    )
    save_predictions(
        results_dir / "val_predictions.csv", splits["validation"], validation_scores, threshold
    )

    test_ids = [actor_id for pair in splits["test"] for actor_id in (pair.source_id, pair.target_id)]
    test_cache = encode_actor_cache(model, actors, test_ids, batch_size)
    test_scores = score_pairs(model, splits["test"], test_cache)
    result = evaluate_pairs(splits["test"], test_scores, threshold)
    save_predictions(results_dir / "test_predictions.csv", splits["test"], test_scores, threshold)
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


if __name__ == "__main__":
    main()
