from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UIL_ROOT = PROJECT_ROOT.parent
MODELS_ROOT = UIL_ROOT / "Models"


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _resolve_from(base: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def _detect_project_root(config_path: Path) -> Path:
    for candidate in (config_path.parent, *config_path.parents):
        if (candidate / "src" / "hmm").is_dir() and (candidate / "configs").is_dir():
            return candidate.resolve()
    return PROJECT_ROOT.resolve()


def _validate_mode(config: Mapping[str, Any]) -> None:
    mode = config["project"]["mode"]
    if mode == "strict":
        if config["preprocessing"].get("max_tuples_per_user") is not None:
            raise ValueError("strict 模式必须保留完整笛卡尔积，max_tuples_per_user 必须为 null")
        frozen = [
            name
            for name, section in config["models"].items()
            if isinstance(section, Mapping) and "trainable" in section and not section["trainable"]
        ]
        if frozen:
            raise ValueError(f"strict 模式禁止冻结编码器: {frozen}")
        if config["training"].get("bidirectional_bpr", False):
            raise ValueError("strict 模式默认只允许 source-to-target BPR")
        if config["project"]["model_label"] != "HMM":
            raise ValueError("strict 模式的 model_label 必须为 HMM")
    elif mode == "low_vram":
        if config["project"]["model_label"] != "HMM-LowVRAM":
            raise ValueError("low_vram 模式必须标记为 HMM-LowVRAM")
    elif mode == "crosslingual_adapted":
        if config["project"]["model_label"] != "HMM-CrossLingual-Adapted":
            raise ValueError("crosslingual_adapted 模式的 model_label 必须为 HMM-CrossLingual-Adapted")
        if "xlmr" not in config.get("models", {}):
            raise ValueError("crosslingual_adapted 模式必须在 models 中提供 xlmr 配置")
        if "mclip" not in config.get("models", {}):
            raise ValueError("crosslingual_adapted 模式必须在 models 中提供 mclip 配置")
    else:
        raise ValueError(f"不支持的实验模式: {mode}")


def load_config(
    path: str | Path,
    dataset_root: str | Path | None = None,
    output_root: str | Path | None = None,
) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError("配置文件顶层必须是映射")

    config = deepcopy(loaded)
    project_root = _detect_project_root(config_path)
    configured_data_root = dataset_root or config["project"]["data_root"]
    configured_output_root = output_root or config["project"]["output_root"]
    data_root = _resolve_from(project_root, configured_data_root)
    resolved_output_root = _resolve_from(project_root, configured_output_root)
    if not data_root.is_dir():
        raise FileNotFoundError(f"数据集根目录不存在: {data_root}")
    if _is_relative_to(resolved_output_root, data_root):
        raise ValueError(f"输出目录禁止位于只读数据集内: {resolved_output_root}")
    if not _is_relative_to(resolved_output_root, project_root):
        raise ValueError(f"项目产物必须位于 HMM 目录内: {resolved_output_root}")

    manifest = _resolve_from(project_root, config["models"]["manifest_path"])
    node2vec_dir = _resolve_from(project_root, config["paths"]["node2vec_dir"])
    features = config.setdefault("features", {})
    if "enabled" not in features:
        features["enabled"] = False
    if "cache_dir" not in features:
        features["cache_dir"] = str(resolved_output_root / "feature_cache" / config["project"]["experiment_name"])
    feature_cache_dir = _resolve_from(project_root, features["cache_dir"])
    if _is_relative_to(feature_cache_dir, data_root):
        raise ValueError("特征缓存禁止写入数据集目录")
    if not _is_relative_to(feature_cache_dir, project_root):
        raise ValueError("特征缓存必须位于 HMM 目录内")
    features["cache_dir"] = str(feature_cache_dir)
    if _is_relative_to(node2vec_dir, data_root):
        raise ValueError("Node2Vec 产物禁止写入数据集目录")
    if not _is_relative_to(node2vec_dir, project_root):
        raise ValueError("Node2Vec 产物必须位于 HMM 目录内")

    config["_config_path"] = str(config_path)
    config["_project_root"] = str(project_root)
    config["project"]["data_root"] = str(data_root)
    config["project"]["output_root"] = str(resolved_output_root)
    config["models"]["manifest_path"] = str(manifest)
    config["paths"]["node2vec_dir"] = str(node2vec_dir)
    _validate_mode(config)
    return config


def apply_path_overrides(config: Mapping[str, Any], overrides: Mapping[str, str | None]) -> dict[str, Any]:
    cloned = deepcopy(dict(config))
    root = Path(cloned["project"]["data_root"])
    for key, value in overrides.items():
        if value is None:
            continue
        resolved = Path(value).expanduser().resolve()
        try:
            relative = resolved.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"数据文件必须位于配置的数据集根目录内: {resolved}") from exc
        cloned["paths"][key] = str(relative)
    return cloned


def data_path(config: Mapping[str, Any], key: str) -> Path:
    root = Path(config["project"]["data_root"]).resolve()
    candidate = _resolve_from(root, config["paths"][key])
    if not _is_relative_to(candidate, root):
        raise ValueError(f"数据路径越出 data_root: {candidate}")
    return candidate


def load_model_manifest(config: Mapping[str, Any]) -> dict[str, Any]:
    manifest_path = Path(config["models"]["manifest_path"])
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"模型清单不存在: {manifest_path}。请先运行 scripts/download_models.py"
        )
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    mode = str(config["project"]["mode"])
    if mode == "crosslingual_adapted":
        required = {
            "xlmr",
            "xlmr_large",
            "mclip",
            "vivit",
            "clip_text_image",
            "clip_text_video",
            "resnet101_weights",
        }
    else:
        required = {"bert", "vivit", "clip_text_image", "clip_text_video", "resnet101_weights"}
    missing = sorted(required - set(manifest))
    if missing:
        raise ValueError(f"模型清单缺少条目: {missing}")
    for key in required:
        model_path = Path(manifest[key]["path"]).expanduser().resolve()
        if not model_path.exists():
            raise FileNotFoundError(f"模型清单条目 {key} 不存在: {model_path}")
        if not _is_relative_to(model_path, MODELS_ROOT.resolve()):
            raise ValueError(f"网络模型必须位于 UIL/Models: {model_path}")
        manifest[key]["path"] = str(model_path)
    return manifest


def create_run_directory(config: Mapping[str, Any], run_id: str | None = None) -> Path:
    root = Path(config["project"]["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    if run_id is not None:
        normalized = run_id.strip()
        if not normalized or normalized in {".", ".."} or Path(normalized).name != normalized:
            raise ValueError(f"run_id 必须是单个安全目录名: {run_id!r}")
        run_dir = (root / normalized).resolve()
        if not _is_relative_to(run_dir, root.resolve()):
            raise ValueError(f"run_id 越出输出目录: {run_id!r}")
        run_dir.mkdir(parents=False, exist_ok=False)
        return run_dir

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = config["project"]["experiment_name"]
    run_dir = root / f"{timestamp}_{name}"
    suffix = 1
    while run_dir.exists():
        run_dir = root / f"{timestamp}_{name}_{suffix}"
        suffix += 1
    run_dir.mkdir(parents=False, exist_ok=False)
    return run_dir


def serializable_config(config: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in deepcopy(dict(config)).items() if not key.startswith("_")}


def save_yaml(data: Mapping[str, Any], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(dict(data), handle, allow_unicode=True, sort_keys=False)


def save_json(data: Any, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)