#!/usr/bin/env python
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import torch

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from config import load_config, load_json, save_json, serializable_config
from data import EpochNegativeSampler, batch_triplets, load_actor_repository, load_graphs, load_pair_splits
from evaluate import encode_actor_cache, evaluate_2afc, run_evaluation
from losses import bpr_loss, domain_classification_loss
from model import HMMModel
from runtime import Timer
from utils import (
    JSONTrainLogger,
    archive_existing_run,
    capture_environment,
    ensure_within_uil,
    get_beijing_time,
    seed_everything,
    setup_uil_environment,
)


def _optimizer_step(
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
) -> None:
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 HMM 并基于验证集选出最优模型")
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--dataset-root", type=str, default=None)
    parser.add_argument("--output-root", type=str, default=None)
    args = parser.parse_args()

    config = load_config(args.config, dataset_root=args.dataset_root, output_root=args.output_root)
    dataset_name = config["data"]["dataset_name"]
    exp_name = config["experiment"]["name"]
    setup_uil_environment(dataset_name)

    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        config["training"]["batch_size"] = args.batch_size
    if args.learning_rate is not None:
        config["training"]["learning_rate"] = args.learning_rate

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("训练请求 CUDA，但未检测到可用 GPU。")
    device = torch.device(args.device)

    output_dir = ensure_within_uil(config["paths"]["output_root"])
    archive_existing_run(output_dir)

    checkpoint_dir = output_dir / "checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "logs").mkdir(parents=True, exist_ok=True)
    (output_dir / "results").mkdir(parents=True, exist_ok=True)

    logger = JSONTrainLogger(output_dir / "logs" / "train.json", experiment_name=exp_name)
    seed = int(config["training"]["seed"])
    seed_everything(seed)

    meta_file = output_dir / "results" / "run_metadata.json"
    run_metadata = load_json(meta_file) if meta_file.is_file() else {}
    run_metadata.update({
        "project": "HMM",
        "dataset": dataset_name,
        "experiment": exp_name,
        "seed": seed,
        "config": serializable_config(config),
        "environment": capture_environment(device),
        "start_time": get_beijing_time().isoformat(),
        "status": "running",
    })
    save_json(run_metadata, meta_file)
    logger.log(stage="train_start", level="INFO", message=f"开始训练: dataset={dataset_name}, exp={exp_name}, seed={seed}, device={device}")

    actors = load_actor_repository(config)
    src_platform, tgt_platform = config["data"]["source_platform"], config["data"]["target_platform"]
    graphs = load_graphs(config, actors)
    splits = load_pair_splits(config, actors.ids(src_platform), actors.ids(tgt_platform))
    train_pairs, val_pairs = splits["train"], splits["validation"]

    model = HMMModel(config, graphs).to(device)
    t_cfg = config["training"]
    lr = float(t_cfg["learning_rate"])
    encoder_lr = float(t_cfg.get("encoder_learning_rate", lr))
    disc_lr = float(t_cfg.get("discriminator_learning_rate", 1e-4))
    weight_decay = float(t_cfg.get("weight_decay", 0.0))

    encoder_params = list(model.semantic_encoder.parameters()) + list(model.graph_encoder.parameters())
    disc_params = list(model.domain_discriminator.parameters())
    optimizer = torch.optim.Adam([{"params": encoder_params, "lr": encoder_lr}], weight_decay=weight_decay)
    disc_optimizer = torch.optim.Adam(disc_params, lr=disc_lr, weight_decay=weight_decay)

    amp_enabled = bool(t_cfg.get("mixed_precision", True) and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    disc_scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    train_sampler = EpochNegativeSampler(train_pairs, seed)
    epochs, batch_size = int(t_cfg["epochs"]), int(t_cfg["batch_size"])
    lambda_adv = float(t_cfg.get("lambda_adv", 0.05))
    eval_metrics = list(config["evaluation"]["metrics"])
    eval_batch = int(config.get("evaluation", {}).get("actor_batch_size", batch_size))

    planned = list(batch_triplets(train_sampler.sample_epoch(0, shuffle=False), batch_size))
    total_steps = max(1, len(planned)) * epochs
    global_step, best_val_score, best_epoch = 0, float("-inf"), 0
    best_model_path = checkpoint_dir / "best_model.pt"

    for epoch in range(1, epochs + 1):
        with Timer() as epoch_timer:
            model.train()
            batches = list(batch_triplets(train_sampler.sample_epoch(epoch), batch_size))
            total_loss = 0.0
            for batch in batches:
                adv_coeff = lambda_adv * min(1.0, global_step / max(1, total_steps - 1))
                unique_ids = list(dict.fromkeys(
                    aid for item in batch for aid in (item.source_id, item.positive_target_id, *item.negative_target_ids)
                ))
                records = [actors[aid] for aid in unique_ids]
                id_to_idx = {aid: idx for idx, aid in enumerate(unique_ids)}
                domain_labels = torch.tensor([0 if r.platform == src_platform else 1 for r in records], device=device)

                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                    embeddings = model.encode_users(records)
                    src_emb = torch.stack([embeddings[id_to_idx[x.source_id]] for x in batch for _ in x.negative_target_ids])
                    pos_emb = torch.stack([embeddings[id_to_idx[x.positive_target_id]] for x in batch for _ in x.negative_target_ids])
                    neg_emb = torch.stack([embeddings[id_to_idx[nid]] for x in batch for nid in x.negative_target_ids])
                    ranking_loss = bpr_loss(model.score(src_emb, pos_emb), model.score(src_emb, neg_emb))
                    disc_loss = domain_classification_loss(model.discriminate(embeddings.detach()), domain_labels)

                disc_scaler.scale(disc_loss).backward()
                _optimizer_step(disc_optimizer, disc_scaler)

                for p in disc_params:
                    p.requires_grad_(False)
                try:
                    with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                        dom_loss = domain_classification_loss(model.discriminate(embeddings), domain_labels)
                        loss = ranking_loss - adv_coeff * dom_loss
                    scaler.scale(loss).backward()
                    _optimizer_step(optimizer, scaler)
                finally:
                    for p in disc_params:
                        p.requires_grad_(True)

                total_loss += float(loss.detach().item())
                global_step += 1

            model.eval()
            val_ids = [aid for p in val_pairs for aid in (p.source_id, p.target_id)]
            val_cache = encode_actor_cache(model, actors, val_ids, batch_size=eval_batch)
            val_metrics = evaluate_2afc(val_pairs, val_cache, eval_metrics)
            val_score = float(val_metrics.get("accuracy", 0.0))
            improved = val_score > best_val_score
            if improved:
                best_val_score, best_epoch = val_score, epoch
                torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "best_val_score": best_val_score, "val_metrics": val_metrics}, best_model_path)

        logger.log_epoch(
            epoch=epoch,
            total_epochs=epochs,
            train_loss=total_loss / max(1, len(batches)),
            learning_rate=encoder_lr,
            duration_seconds=epoch_timer.elapsed(),
            validation_metrics=val_metrics,
            best_updated=improved,
        )

    print(f"\n[✓] 训练完成: best_epoch={best_epoch}, val_acc={best_val_score:.4f}")
    run_evaluation(
        config=config,
        checkpoint_path=best_model_path,
        device=device,
        split_name="test",
        logger=logger,
        extra_metadata={"status": "completed", "end_time": get_beijing_time().isoformat(), "best_epoch": best_epoch, "best_validation_score": best_val_score},
        actors=actors,
        splits=splits,
        model=model,
    )


if __name__ == "__main__":
    main()
