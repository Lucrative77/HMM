from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping

import yaml

from utils import PROJECT_ROOT, ensure_within_uil


def _enforce_fp16_dtype(raw_value: Any, field_name: str, allow_auto: bool = False) -> str:
    """校验并固定精度配置为 float16 (fp16)。"""
    normalized = str(raw_value if raw_value is not None else "float16").strip().lower()
    allowed = {"float16", "fp16"} | ({"auto"} if allow_auto else set())
    if normalized not in allowed:
        raise ValueError(f"{field_name} 固定为 float16 (fp16)，不支持的值: {raw_value}")
    return "float16"


def _resolve_path(root: Path, path_str: str) -> Path:
    p = Path(path_str).expanduser()
    return p if p.is_absolute() else (root / p).resolve()


def load_config(
    config_path: str | Path,
    dataset_root: str | None = None,
    output_root: str | None = None,
) -> dict[str, Any]:
    """读取、校验并解析 YAML 实验配置。"""
    cfg_file = _resolve_path(PROJECT_ROOT, str(config_path))
    if not cfg_file.is_file():
        raise FileNotFoundError(f"配置文件不存在: {cfg_file}")

    config = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
    exp_name = str(config.setdefault("experiment", {}).setdefault("name", cfg_file.stem))
    data_cfg = config.setdefault("data", {})
    dataset_name = str(data_cfg.setdefault("dataset_name", cfg_file.parent.name))
    paths = config.setdefault("paths", {})

    paths["dataset_root"] = str(_resolve_path(PROJECT_ROOT, dataset_root or paths.get("dataset_root", f"../Dataset/{dataset_name}")))
    paths["models_root"] = str(_resolve_path(PROJECT_ROOT, paths.get("models_root", "../Models")))
    paths["processed_root"] = str(_resolve_path(PROJECT_ROOT, paths.get("processed_root", f"processed/{dataset_name}")))

    resolved_out = _resolve_path(PROJECT_ROOT, output_root or paths.get("output_root", f"outputs/{dataset_name}/{exp_name}"))
    if resolved_out.name != exp_name:
        resolved_out = resolved_out / exp_name
    paths["output_root"] = str(resolved_out)

    proc_root = Path(paths["processed_root"])
    features = config.setdefault("features", {})
    features["image_path"] = str(_resolve_path(PROJECT_ROOT, features.get("image_path", str(proc_root / "common" / "image_features.pt"))))
    features["video_path"] = str(_resolve_path(PROJECT_ROOT, features.get("video_path", str(proc_root / "common" / "video_features.pt"))))
    features["text_path"] = str(_resolve_path(PROJECT_ROOT, features.get("text_path", str(proc_root / exp_name / "text_features.pt"))))
    paths["social_path"] = str(_resolve_path(PROJECT_ROOT, paths.get("social_path", str(proc_root / "common" / "social_features.pt"))))

    for out_p in (
        paths["output_root"],
        paths["processed_root"],
        features["image_path"],
        features["video_path"],
        features["text_path"],
        paths["social_path"],
    ):
        ensure_within_uil(out_p)

    training = config.setdefault("training", {})
    config["seed"] = int(training.setdefault("seed", 43))

    eval_cfg = config.setdefault("evaluation", {})
    if not eval_cfg.get("metrics"):
        eval_cfg["metrics"] = ["accuracy", "precision", "recall", "f1"]

    features["dtype"] = _enforce_fp16_dtype(features.get("dtype", "float16"), "features.dtype")
    runtime = config.setdefault("runtime", {})
    runtime["mixed_precision_dtype"] = _enforce_fp16_dtype(
        runtime.get("mixed_precision_dtype", "float16"), "runtime.mixed_precision_dtype", allow_auto=True
    )
    return config


def data_path(config: Mapping[str, Any], key: str) -> Path:
    """获取数据集子文件绝对路径（基于 paths.dataset_root）。"""
    ds_root = Path(config["paths"]["dataset_root"])
    src, tgt = config["data"]["source_platform"], config["data"]["target_platform"]
    defaults = {
        "source_actors": f"{src}/actors.jsonl",
        "target_actors": f"{tgt}/actors.jsonl",
        "source_edges": f"{src}/edges.jsonl",
        "target_edges": f"{tgt}/edges.jsonl",
        "train_pairs": "pairs/train.jsonl",
        "val_pairs": "pairs/val.jsonl",
        "test_pairs": "pairs/test.jsonl",
    }
    rel = config.get("paths", {}).get(key, defaults.get(key, key))
    p = Path(rel)
    return p if p.is_absolute() else ds_root / p


def load_model_paths(config: Mapping[str, Any]) -> dict[str, Path]:
    """解析 config.models 下本地模型绝对路径。"""
    models_root = Path(config["paths"]["models_root"])
    resolved: dict[str, Path] = {}
    for key, spec in config.get("models", {}).items():
        raw_path = spec["path"] if isinstance(spec, dict) else spec
        p = Path(str(raw_path))
        resolved[key] = p if p.is_absolute() else (models_root / p).resolve()
    return resolved


def save_json(data: Any, path: str | Path, indent: int = 2) -> None:
    p = ensure_within_uil(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=indent), encoding="utf-8")


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def serializable_config(config: Mapping[str, Any]) -> dict[str, Any]:
    return copy.deepcopy({k: v for k, v in config.items() if not str(k).startswith("_")})
