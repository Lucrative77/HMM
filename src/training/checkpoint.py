from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch


def _rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    epoch: int,
    best_validation_loss: float,
    best_epoch: int,
    bad_epochs: int,
    history: list[dict[str, Any]],
    metadata: Mapping[str, Any] | None = None,
) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": int(epoch),
            "best_validation_loss": float(best_validation_loss),
            "best_epoch": int(best_epoch),
            "bad_epochs": int(bad_epochs),
            "classification_threshold": 0.5,
            "history": history,
            "rng_state": _rng_state(),
            "metadata": dict(metadata or {}),
        },
        temporary,
    )
    temporary.replace(output)


def save_selected_threshold(
    path: str | Path,
    threshold: float,
    validation_metrics: Mapping[str, float | int],
    criterion: str,
) -> None:
    """将最佳模型在验证集上选出的最终阈值原子写回 checkpoint。"""

    selected = float(threshold)
    if not 0.0 <= selected <= 1.0:
        raise ValueError(f"classification_threshold 必须位于 [0, 1]: {selected}")
    checkpoint_path = Path(path)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    payload["classification_threshold"] = selected
    payload["threshold_selection"] = {
        "selection_split": "validation",
        "criterion": str(criterion),
    }
    payload["validation_metrics_at_selected_threshold"] = dict(validation_metrics)
    temporary = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(checkpoint_path)


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    restore_rng: bool = False,
    expected_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=False)
    if expected_metadata is not None:
        actual_metadata = checkpoint.get("metadata")
        expected = dict(expected_metadata)
        if actual_metadata != expected:
            raise ValueError(
                "checkpoint 的数据集、实验配置、特征格式、train/val/test 划分或选择策略"
                "与当前配置不一致；必须重新训练，不能继续使用旧 checkpoint。"
            )
    model.load_state_dict(checkpoint["model"])
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scaler is not None and "scaler" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler"])
    if restore_rng and "rng_state" in checkpoint:
        _restore_rng_state(checkpoint["rng_state"])
    return checkpoint
