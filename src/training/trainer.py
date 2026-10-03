from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from data.actor_dataset import ActorRepository
from data.pair_dataset import PairRecord
from evaluation.evaluator import encode_actor_cache, probabilities_from_logits, score_pair_logits
from evaluation.threshold import select_validation_threshold
from losses.adversarial import domain_classification_loss
from losses.bpr import bpr_loss
from models.hmm import HMMModel

from .checkpoint import load_checkpoint, save_checkpoint
from .negative_sampler import EpochNegativeSampler, batch_triplets

LOGGER = logging.getLogger("hmm.trainer")


def _resolve_amp_dtype(config: Mapping[str, Any], device: torch.device) -> torch.dtype:
    requested = str(config.get("runtime", {}).get("mixed_precision_dtype", "auto"))
    if device.type != "cuda":
        return torch.float32
    major, _ = torch.cuda.get_device_capability(device)
    if requested == "auto":
        return torch.bfloat16 if major >= 8 else torch.float16
    if requested == "bfloat16":
        if major < 8:
            raise RuntimeError("当前 GPU 不支持 BF16，请使用 mixed_precision_dtype: auto 或 float16")
        return torch.bfloat16
    if requested == "float16":
        return torch.float16
    raise ValueError(f"不支持的 mixed_precision_dtype: {requested!r}")


class HMMTrainer:
    def __init__(
        self,
        model: HMMModel,
        actors: ActorRepository,
        train_pairs: Sequence[PairRecord],
        validation_pairs: Sequence[PairRecord],
        config: Mapping[str, Any],
        run_dir: Path,
        device: torch.device,
    ) -> None:
        self.model = model.to(device)
        self.actors = actors
        self.train_pairs = list(train_pairs)
        self.validation_pairs = list(validation_pairs)
        self.config = config
        self.run_dir = run_dir
        self.device = device
        self.checkpoint_metadata = {
            "dataset_name": str(config["project"]["dataset_name"]),
            "experiment_name": str(config["project"]["experiment_name"]),
            "model_mode": str(config["project"]["mode"]),
            "feature_cache_format": str(config["features"]["format"]),
            "pair_split_fingerprints": dict(config.get("_pair_split_fingerprints", {})),
            "model_selection": "min_validation_bce",
            "threshold_selection": "max_accuracy_then_f1_closest_0.5_then_smaller",
        }
        training = config["training"]
        self.optimizer = torch.optim.Adam(
            model.parameter_groups(training["encoder_learning_rate"], training["learning_rate"]),
            weight_decay=float(training["weight_decay"]),
        )
        self.validation_criterion = torch.nn.BCEWithLogitsLoss()
        self.amp_enabled = bool(training["mixed_precision"] and device.type == "cuda")
        self.amp_dtype = _resolve_amp_dtype(config, device)
        scaler_enabled = self.amp_enabled and self.amp_dtype == torch.float16
        self.scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
        if device.type == "cuda":
            major, _ = torch.cuda.get_device_capability(device)
            torch.backends.cuda.matmul.allow_tf32 = major >= 8
            torch.backends.cudnn.allow_tf32 = major >= 8
        LOGGER.info(
            "mixed_precision enabled=%s dtype=%s grad_scaler=%s gpu=%s",
            self.amp_enabled,
            self.amp_dtype,
            scaler_enabled,
            torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        )
        self.negative_sampler = EpochNegativeSampler(
            train_pairs,
            int(config["seed"]),
        )
        lr_schedule = str(training.get("lr_schedule", "constant"))
        if lr_schedule == "cosine":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=max(1, int(training["epochs"]))
            )
        elif lr_schedule == "constant":
            self.scheduler = None
        else:
            raise ValueError(f"不支持的 lr_schedule: {lr_schedule!r}，可选 constant/cosine")
        self.history: list[dict[str, Any]] = []
        self.start_epoch = 1
        self.best_validation_loss = float("inf")
        self.best_epoch = 0
        self.bad_epochs = 0
        resume = training.get("resume_from")
        if resume:
            state = load_checkpoint(
                resume,
                self.model,
                self.optimizer,
                self.scaler,
                restore_rng=True,
                expected_metadata=self.checkpoint_metadata,
            )
            self.start_epoch = int(state["epoch"]) + 1
            self.best_validation_loss = float(
                state.get("best_validation_loss", self.best_validation_loss)
            )
            self.best_epoch = int(state.get("best_epoch", 0))
            self.bad_epochs = int(
                state.get("bad_epochs", max(0, int(state["epoch"]) - self.best_epoch))
            )
            self.history = list(state.get("history", []))

    def _optimizer_step(self) -> None:
        clip_norm = float(self.config["training"]["gradient_clip_norm"])
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip_norm)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)

    def _grl_coefficient(self, epoch: int) -> float:
        """当前 epoch 的 GRL 梯度反转系数。

        constant: 恒为 grl_lambda（历史行为，对抗梯度全程全强度扰动）。
        decay: 从 grl_lambda 线性衰减到 grl_lambda_min。BPR 早收敛（loss 可低至
        0.004），若对抗项权重不变，收敛后它会成为 loss 主导并持续扰动已对齐的
        表示（观测到 epoch 45 时对抗项贡献 ~94% loss、val F1 卡在 0.75~0.77）。
        衰减使对抗只在前期帮助跨域对齐，后期让 BPR 微调不再受干扰。
        """
        training = self.config["training"]
        schedule = str(training.get("grl_schedule", "constant"))
        peak = float(training.get("grl_lambda", 1.0))
        if schedule == "constant":
            return peak
        if schedule == "decay":
            floor = float(training.get("grl_lambda_min", 0.0))
            total = max(1, int(training["epochs"]))
            progress = min(1.0, max(0.0, (epoch - 1) / total))
            return peak + (floor - peak) * progress
        raise ValueError(f"不支持的 grl_schedule: {schedule!r}（可选 constant/decay）")

    def _train_epoch(self, epoch: int) -> dict[str, Any]:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        training = self.config["training"]
        triplets = self.negative_sampler.sample_epoch(epoch)
        batches = list(batch_triplets(triplets, int(training["batch_size"])))
        accumulation = int(training["gradient_accumulation_steps"])
        adversarial_enabled = not self.config["ablation"].get("disable_adversarial", False)
        grl_coefficient = self._grl_coefficient(epoch) if adversarial_enabled else 0.0
        total_loss = total_bpr = total_domain = 0.0
        negative_sources: Counter[str] = Counter()
        tuple_count_sum = 0
        actor_encodings = 0
        for batch_index, batch in enumerate(batches, start=1):
            unique_ids = list(
                dict.fromkeys(
                    actor_id
                    for triplet in batch
                    for actor_id in (
                        triplet.source_id,
                        triplet.positive_target_id,
                        *triplet.negative_target_ids,
                    )
                )
            )
            records = [self.actors[actor_id] for actor_id in unique_ids]
            index = {actor_id: offset for offset, actor_id in enumerate(unique_ids)}
            try:
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=self.amp_dtype,
                    enabled=self.amp_enabled,
                ):
                    embeddings, stats, _ = self.model.encode_users(records)
                    source = torch.stack(
                        [
                            embeddings[index[item.source_id]]
                            for item in batch
                            for _ in item.negative_target_ids
                        ]
                    )
                    positive = torch.stack(
                        [
                            embeddings[index[item.positive_target_id]]
                            for item in batch
                            for _ in item.negative_target_ids
                        ]
                    )
                    negative = torch.stack(
                        [
                            embeddings[index[negative_id]]
                            for item in batch
                            for negative_id in item.negative_target_ids
                        ]
                    )
                    positive_scores = self.model.score(source, positive)
                    negative_scores = self.model.score(source, negative)
                    ranking_loss = bpr_loss(positive_scores, negative_scores)
                    if not adversarial_enabled:
                        domain_loss = ranking_loss.new_zeros(())
                    else:
                        source_platform = self.config["project"]["source_platform"]
                        labels = torch.tensor(
                            [0 if record.platform == source_platform else 1 for record in records],
                            device=self.device,
                        )
                        logits = self.model.discriminate(embeddings, grl_coefficient)
                        domain_loss = domain_classification_loss(logits, labels)
                    loss = ranking_loss + float(training["lambda_adv"]) * domain_loss
                    scaled_loss = loss / accumulation
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"epoch={epoch} batch={batch_index} 出现 NaN/Inf loss")
                self.scaler.scale(scaled_loss).backward()
                if batch_index % accumulation == 0 or batch_index == len(batches):
                    self._optimizer_step()
            except torch.cuda.OutOfMemoryError as exc:
                torch.cuda.empty_cache()
                mode = self.config["project"]["model_label"]
                raise RuntimeError(
                    f"{mode} 在 epoch={epoch}, batch={batch_index}, unique_accounts={len(records)} 发生 CUDA OOM。"
                    "请减小当前配置的 training.batch_size 或 preprocessing.max_tuples_per_user。"
                ) from exc
            total_loss += float(loss.detach().item())
            total_bpr += float(ranking_loss.detach().item())
            total_domain += float(domain_loss.detach().item())
            negative_sources.update(source for item in batch for source in item.negative_sources)
            tuple_count_sum += sum(item.used_tuple_count for item in stats)
            actor_encodings += len(stats)
        denominator = max(1, len(batches))
        return {
            "loss": total_loss / denominator,
            "bpr_loss": total_bpr / denominator,
            "domain_loss": total_domain / denominator,
            "grl_coefficient": grl_coefficient,
            "negative_sources": dict(negative_sources),
            "mean_tuples_per_encoded_actor": tuple_count_sum / max(1, actor_encodings),
            "triplets": len(triplets),
        }

    def _validate(self) -> dict[str, Any]:
        actor_ids = [actor_id for pair in self.validation_pairs for actor_id in (pair.source_id, pair.target_id)]
        cache = encode_actor_cache(
            self.model,
            self.actors,
            actor_ids,
            int(self.config["evaluation"]["actor_batch_size"]),
        )
        logits = score_pair_logits(self.model, self.validation_pairs, cache)
        labels = [pair.label for pair in self.validation_pairs]
        logit_tensor = torch.tensor(logits, dtype=torch.float32)
        if logit_tensor.numel() == 0 or not bool(torch.isfinite(logit_tensor).all()):
            raise RuntimeError("验证集必须包含有限的二分类 logits")
        validation_loss = self.validation_criterion(
            logit_tensor,
            torch.tensor(labels, dtype=torch.float32),
        ).item()
        probabilities = probabilities_from_logits(logits)
        criterion = str(
            self.config["evaluation"].get("threshold_criterion", "max_accuracy_then_f1")
        )
        selection = select_validation_threshold(labels, probabilities, criterion=criterion)
        return {
            "loss": validation_loss,
            "threshold": selection.threshold,
            **selection.metrics.to_dict(),
        }

    def fit(self) -> dict[str, Any]:
        training = self.config["training"]
        epochs = int(training["epochs"])
        early = training["early_stopping"]
        stale_epochs = self.bad_epochs
        for epoch in range(self.start_epoch, epochs + 1):
            train_metrics = self._train_epoch(epoch)
            validation_metrics = self._validate()
            entry = {"epoch": epoch, "train": train_metrics, "validation": validation_metrics}
            self.history.append(entry)
            with (self.run_dir / "logs" / "history.json").open("w", encoding="utf-8") as handle:
                json.dump(self.history, handle, ensure_ascii=False, indent=2)
            current_validation_loss = float(validation_metrics["loss"])
            improved = current_validation_loss < self.best_validation_loss
            if improved:
                self.best_validation_loss = current_validation_loss
                self.best_epoch = epoch
                stale_epochs = 0
                save_checkpoint(
                    self.run_dir / "checkpoint" / "best_model.pt",
                    self.model,
                    self.optimizer,
                    self.scaler,
                    epoch,
                    self.best_validation_loss,
                    self.best_epoch,
                    stale_epochs,
                    self.history,
                    self.checkpoint_metadata,
                )
            else:
                stale_epochs += 1
            self.bad_epochs = stale_epochs
            save_checkpoint(
                self.run_dir / "checkpoint" / "last_model.pt",
                self.model,
                self.optimizer,
                self.scaler,
                epoch,
                self.best_validation_loss,
                self.best_epoch,
                stale_epochs,
                self.history,
                self.checkpoint_metadata,
            )
            LOGGER.info(
                "epoch=%d loss=%.6f val_loss=%.6f val_f1=%.6f val_accuracy=%.6f "
                "threshold=%.6f best_epoch=%d",
                epoch,
                train_metrics["loss"],
                validation_metrics["loss"],
                validation_metrics["f1"],
                validation_metrics["accuracy"],
                validation_metrics["threshold"],
                self.best_epoch,
            )
            if self.scheduler is not None:
                self.scheduler.step()
            if early.get("enabled", True) and stale_epochs >= int(early["patience"]):
                LOGGER.info("验证 BCE 连续 %d 个 epoch 未降低，提前停止", stale_epochs)
                break
        load_checkpoint(
            self.run_dir / "checkpoint" / "best_model.pt",
            self.model,
            expected_metadata=self.checkpoint_metadata,
        )
        return {
            "best_epoch": self.best_epoch,
            "best_validation_loss": self.best_validation_loss,
            "epochs_completed": len(self.history),
        }
