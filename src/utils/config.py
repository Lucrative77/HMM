from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UIL_ROOT = PROJECT_ROOT.parent
MODELS_ROOT = UIL_ROOT / "Models"
MCLIP_MODES = frozenset({"xlmr_mclip", "mbert_mclip"})
DATASET_PLATFORMS = {
    "douban-imdb": ("douban", "imdb"),
    "allocine-kinopoisk": ("allocine", "kinopoisk"),
}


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
        source_root = candidate / "src"
        if (
            (source_root / "models").is_dir()
            and (source_root / "utils").is_dir()
            and (candidate / "configs").is_dir()
        ):
            return candidate.resolve()
    return PROJECT_ROOT.resolve()


def _validate_mode(config: Mapping[str, Any]) -> None:
    mode = config["project"]["mode"]
    if mode == "bert_clip":
        if config["project"]["model_label"] != "HMM-BERT-CLIP":
            raise ValueError("bert_clip 模式的 model_label 必须为 HMM-BERT-CLIP")
        if "bert" not in config.get("models", {}):
            raise ValueError("bert_clip 模式必须在 models 中提供 bert 配置")
    elif mode == "xlmr_mclip":
        if config["project"]["model_label"] != "HMM-XLM-R-M-CLIP":
            raise ValueError("xlmr_mclip 模式的 model_label 必须为 HMM-XLM-R-M-CLIP")
        if "xlmr" not in config.get("models", {}):
            raise ValueError("xlmr_mclip 模式必须在 models 中提供 xlmr 配置")
        if "mclip" not in config.get("models", {}):
            raise ValueError("xlmr_mclip 模式必须在 models 中提供 mclip 配置")
    elif mode == "mbert_mclip":
        if config["project"]["model_label"] != "HMM-mBERT-M-CLIP":
            raise ValueError("mbert_mclip 模式的 model_label 必须为 HMM-mBERT-M-CLIP")
        if "bert" not in config.get("models", {}):
            raise ValueError("mbert_mclip 模式必须在 models 中提供 bert 配置")
        if "mclip" not in config.get("models", {}):
            raise ValueError("mbert_mclip 模式必须在 models 中提供 mclip 配置")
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
    project = config.setdefault("project", {})
    experiment = config.get("experiment")
    data = config.get("data")
    paths = config.get("paths")
    if (
        not isinstance(experiment, Mapping)
        or not isinstance(data, Mapping)
        or not isinstance(paths, Mapping)
    ):
        raise ValueError("配置必须提供 experiment、data 和 paths 映射")

    experiment_name = str(experiment.get("name", "")).strip()
    dataset_name = str(data.get("dataset_name", "")).strip()
    source_platform = str(data.get("source_platform", "")).strip()
    target_platform = str(data.get("target_platform", "")).strip()
    if not experiment_name:
        raise ValueError("experiment.name 不能为空")
    if dataset_name not in DATASET_PLATFORMS:
        raise ValueError(f"不支持的数据集 {dataset_name!r}，可选: {sorted(DATASET_PLATFORMS)}")
    expected_platforms = DATASET_PLATFORMS[dataset_name]
    if (source_platform, target_platform) != expected_platforms:
        raise ValueError(
            f"数据集 {dataset_name} 的平台必须为 {expected_platforms}，"
            f"当前为 {(source_platform, target_platform)}"
        )
    if config_path.parent.name != dataset_name:
        raise ValueError(
            f"配置目录必须与 data.dataset_name 一致: {config_path.parent.name!r} != {dataset_name!r}"
        )
    if config_path.stem != experiment_name:
        raise ValueError(
            f"配置文件名必须与 experiment.name 一致: {config_path.stem!r} != {experiment_name!r}"
        )

    required_paths = (
        "dataset_root",
        "models_root",
        "processed_root",
        "output_root",
        "groundtruth_pairs",
    )
    missing_paths = [key for key in required_paths if not paths.get(key)]
    if missing_paths:
        raise ValueError(f"paths 缺少必填路径: {missing_paths}")

    configured_data_root = dataset_root or paths["dataset_root"]
    configured_output_root = output_root or paths["output_root"]
    data_root = _resolve_from(project_root, configured_data_root)
    resolved_output_root = _resolve_from(project_root, configured_output_root)
    if not data_root.is_dir():
        raise FileNotFoundError(f"数据集根目录不存在: {data_root}")
    if data_root.name != dataset_name:
        raise ValueError(
            f"paths.dataset_root 必须指向 {dataset_name} 数据集目录: {data_root}"
        )
    if _is_relative_to(resolved_output_root, data_root):
        raise ValueError(f"输出目录禁止位于只读数据集内: {resolved_output_root}")
    if not _is_relative_to(resolved_output_root, project_root):
        raise ValueError(f"项目产物必须位于 HMM 目录内: {resolved_output_root}")
    expected_output_root = (project_root / "outputs" / dataset_name / experiment_name).resolve()
    if resolved_output_root != expected_output_root:
        raise ValueError(
            "输出目录必须与数据集和配置名一一对应: "
            f"期望 {expected_output_root}，实际 {resolved_output_root}"
        )

    processed_root = _resolve_from(project_root, paths["processed_root"])
    if _is_relative_to(processed_root, data_root):
        raise ValueError(f"编码产物禁止位于只读数据集内: {processed_root}")
    if not _is_relative_to(processed_root, project_root):
        raise ValueError(f"编码产物必须位于 HMM 目录内: {processed_root}")
    expected_processed_root = (project_root / "processed" / dataset_name).resolve()
    if processed_root != expected_processed_root:
        raise ValueError(
            f"processed_root 必须为 {expected_processed_root}，实际为 {processed_root}"
        )

    models_root = _resolve_from(project_root, paths["models_root"])
    if models_root != MODELS_ROOT.resolve():
        raise ValueError(f"网络模型根目录必须为 UIL/Models: {models_root}")
    node2vec_dir = _resolve_from(project_root, config["paths"]["node2vec_dir"])
    features = config.setdefault("features", {})
    if "enabled" not in features:
        features["enabled"] = False
    if "cache_dir" not in features:
        features["cache_dir"] = str(processed_root / experiment_name / "features")
    feature_cache_dir = _resolve_from(project_root, features["cache_dir"])
    if _is_relative_to(feature_cache_dir, data_root):
        raise ValueError("特征缓存禁止写入数据集目录")
    if not _is_relative_to(feature_cache_dir, processed_root):
        raise ValueError("特征缓存必须位于 paths.processed_root 内")
    expected_feature_cache = (processed_root / experiment_name / "features").resolve()
    if feature_cache_dir != expected_feature_cache:
        raise ValueError(
            f"特征缓存必须与配置一一对应: 期望 {expected_feature_cache}，实际 {feature_cache_dir}"
        )
    features["cache_dir"] = str(feature_cache_dir)
    if _is_relative_to(node2vec_dir, data_root):
        raise ValueError("Node2Vec 产物禁止写入数据集目录")
    if not _is_relative_to(node2vec_dir, processed_root):
        raise ValueError("Node2Vec 产物必须位于 paths.processed_root 内")
    expected_node2vec_dir = (processed_root / experiment_name / "node2vec").resolve()
    if node2vec_dir != expected_node2vec_dir:
        raise ValueError(
            f"Node2Vec 目录必须与配置一一对应: 期望 {expected_node2vec_dir}，实际 {node2vec_dir}"
        )

    preprocessing = config.get("preprocessing", {})
    forbidden_limits = [
        key
        for key in ("max_text_units_per_user", "max_images_per_user", "max_videos_per_user")
        if preprocessing.get(key) is not None
    ]
    if forbidden_limits:
        raise ValueError(f"当前项目禁止限制文本、图片或视频数量: {forbidden_limits}")

    precision = str(config.get("runtime", {}).get("mixed_precision_dtype", "auto"))
    if precision not in {"auto", "float16", "bfloat16"}:
        raise ValueError("runtime.mixed_precision_dtype 只能为 auto、float16 或 bfloat16")

    early_stopping = config.get("training", {}).get("early_stopping", {})
    if early_stopping.get("monitor") != "val_loss" or early_stopping.get("mode") != "min":
        raise ValueError("所有实验必须使用验证集 BCE（val_loss）最小值选择最佳模型")
    if config.get("evaluation", {}).get("threshold_criterion") != "max_accuracy_then_f1":
        raise ValueError(
            "所有实验必须使用 max_accuracy_then_f1 选择验证集分类阈值"
        )

    config["_config_path"] = str(config_path)
    config["_project_root"] = str(project_root)
    project["experiment_name"] = experiment_name
    project["dataset_name"] = dataset_name
    project["source_platform"] = source_platform
    project["target_platform"] = target_platform
    project["data_root"] = str(data_root)
    project["output_root"] = str(resolved_output_root)
    config["paths"]["dataset_root"] = str(data_root)
    config["paths"]["models_root"] = str(models_root)
    config["paths"]["processed_root"] = str(processed_root)
    config["paths"]["output_root"] = str(resolved_output_root)
    config["models"]["root"] = str(models_root)
    config["paths"]["node2vec_dir"] = str(node2vec_dir)
    if config.get("graph", {}).get("directed") is not True:
        raise ValueError("graph.directed 必须为 true，以保留数据集中的单向关系")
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


def load_model_paths(config: Mapping[str, Any]) -> dict[str, Any]:
    """从 YAML 中解析并验证本地模型路径，不再依赖额外清单文件。"""

    mode = str(config["project"]["mode"])
    if mode in MCLIP_MODES:
        required = {
            "mclip",
            "vivit",
            "clip_text_image",
            "clip_text_video",
            "resnet",
        }
        required.add("xlmr" if mode == "xlmr_mclip" else "bert")
    else:
        required = {"bert", "vivit", "clip_text_image", "clip_text_video", "resnet"}
    models = config["models"]
    missing = sorted(required - set(models))
    if missing:
        raise ValueError(f"配置文件的 models 缺少条目: {missing}")

    models_root = Path(models["root"]).resolve()
    resolved: dict[str, Any] = {}
    for key in required:
        entry = models[key]
        if not isinstance(entry, Mapping) or "path" not in entry:
            raise ValueError(f"models.{key} 必须提供 path")
        model_path = _resolve_from(models_root, entry["path"])
        if not model_path.exists():
            raise FileNotFoundError(f"模型路径不存在 models.{key}: {model_path}")
        if not _is_relative_to(model_path, models_root):
            raise ValueError(f"网络模型必须位于 UIL/Models: {model_path}")
        resolved[key] = deepcopy(dict(entry))
        resolved[key]["path"] = str(model_path)
        if "identifier" not in resolved[key]:
            if "architecture" in entry:
                pretrained = entry.get("pretrained") or entry.get("weights")
                resolved[key]["identifier"] = (
                    f"{entry['architecture']}/{pretrained}" if pretrained else str(entry["architecture"])
                )

    # HMMModel 沿用明确的权重键名，YAML 中仍保持 resnet 模型的自然命名。
    if "resnet" in resolved:
        resolved["resnet101_weights"] = resolved.pop("resnet")
    return resolved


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
    else:
        run_dir = root
    for name in ("checkpoint", "results", "logs"):
        (run_dir / name).mkdir(exist_ok=True)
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
