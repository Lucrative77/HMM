#!/usr/bin/env python
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import torch

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from config import load_config, load_json, save_json
from data import ActorRepository, PairRecord, load_actor_repository, load_graphs, load_pair_splits
from model import HMMModel, load_checkpoint
from runtime import Timer
from utils import JSONTrainLogger, ensure_within_uil, seed_everything, setup_uil_environment, update_dataset_summary


@torch.no_grad()
def encode_actor_cache(
    model: HMMModel,
    actors: ActorRepository,
    actor_ids: Sequence[str],
    batch_size: int = 64,
) -> dict[str, torch.Tensor]:
    model.eval()
    cache: dict[str, torch.Tensor] = {}
    unique_ids = list(dict.fromkeys(actor_ids))
    for start in range(0, len(unique_ids), batch_size):
        batch_ids = unique_ids[start : start + batch_size]
        embeddings = model.encode_users([actors[aid] for aid in batch_ids])
        for aid, emb in zip(batch_ids, embeddings, strict=True):
            cache[aid] = emb.detach().cpu()
    return cache


def evaluate_2afc(
    pairs: Sequence[PairRecord],
    actor_cache: Mapping[str, torch.Tensor],
    metrics_names: Sequence[str],
) -> dict[str, float]:
    """2AFC (Two-Alternative Forced Choice) 平衡评测。"""
    pos_pairs = [p for p in pairs if p.label == 1]
    neg_by_src = {p.source_id: p for p in pairs if p.label == 0}
    scores = {p.ordered_key: float((actor_cache[p.source_id] * actor_cache[p.target_id]).sum().item()) for p in pairs}

    tp = tn = fp = fn = 0
    for idx, pos in enumerate(pos_pairs):
        neg = neg_by_src.get(pos.source_id)
        if neg is None:
            continue
        true_slot = idx % 2
        cand_a = scores[pos.ordered_key] if true_slot == 0 else scores[neg.ordered_key]
        cand_b = scores[neg.ordered_key] if true_slot == 0 else scores[pos.ordered_key]
        pred_slot = 1 if cand_b >= cand_a else 0
        if true_slot == 1 and pred_slot == 1:
            tp += 1
        elif true_slot == 0 and pred_slot == 0:
            tn += 1
        elif true_slot == 0 and pred_slot == 1:
            fp += 1
        else:
            fn += 1

    accuracy = (tp + tn) / max(1, len(pos_pairs))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2.0 * precision * recall / max(1e-12, precision + recall)) if (precision + recall) else 0.0
    all_metrics = {"accuracy": round(accuracy, 4), "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}
    return {k: all_metrics[k] for k in metrics_names if k in all_metrics}


def run_evaluation(
    config: Mapping[str, Any],
    checkpoint_path: Path | str,
    device: torch.device,
    split_name: str = "test",
    logger: JSONTrainLogger | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
    actors: ActorRepository | None = None,
    splits: Mapping[str, Sequence[PairRecord]] | None = None,
    model: HMMModel | None = None,
) -> dict[str, float]:
    ckpt = Path(checkpoint_path).expanduser().resolve()
    if not ckpt.is_file():
        raise FileNotFoundError(f"未找到 checkpoint: {ckpt}")

    with Timer() as eval_timer:
        if actors is None:
            actors = load_actor_repository(config)
        if splits is None:
            splits = load_pair_splits(config, actors.ids(config["data"]["source_platform"]), actors.ids(config["data"]["target_platform"]))
        pairs = splits.get(split_name, [])
        if not pairs:
            raise ValueError(f"划分 {split_name} 无样本")
        if model is None:
            model = HMMModel(config, load_graphs(config, actors)).to(device)

        load_checkpoint(model, ckpt, device)
        model.eval()

        batch_size = int(config.get("evaluation", {}).get("actor_batch_size", 1))
        actor_cache = encode_actor_cache(model, actors, [aid for p in pairs for aid in (p.source_id, p.target_id)], batch_size)
        metrics = evaluate_2afc(pairs, actor_cache, config["evaluation"]["metrics"])

    out_root = ensure_within_uil(config["paths"]["output_root"])
    results_dir = out_root / "results"
    save_json(metrics, results_dir / "result.json")

    meta_file = results_dir / "run_metadata.json"
    meta = load_json(meta_file) if meta_file.is_file() else {}
    meta.update({"seed": int(config["seed"]), "evaluated_checkpoint": str(ckpt), "evaluated_split": split_name, "test_metrics": metrics})
    if extra_metadata:
        meta.update(extra_metadata)
    save_json(meta, meta_file)

    active_logger = logger or JSONTrainLogger(out_root / "logs" / "train.json", experiment_name=config["experiment"]["name"])
    active_logger.log(stage="evaluate", level="INFO", message=f"评估完成 ({split_name}): {metrics}", duration_seconds=round(eval_timer.elapsed(), 2), metrics=metrics)
    update_dataset_summary(config["data"]["dataset_name"])
    print(f"[✓] 评估完成 ({split_name}, {eval_timer.elapsed():.2f}s): {metrics}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="加载最优模型评估指标")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    args = parser.parse_args()

    config = load_config(args.config)
    setup_uil_environment(config["data"]["dataset_name"])
    seed_everything(int(config["seed"]))
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("评估请求 CUDA，但未检测到可用 GPU。")

    ckpt = args.checkpoint or (Path(config["paths"]["output_root"]) / "checkpoint" / "best_model.pt")
    run_evaluation(config, ckpt, torch.device(args.device), split_name=args.split)


if __name__ == "__main__":
    main()
