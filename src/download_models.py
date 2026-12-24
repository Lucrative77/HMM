#!/usr/bin/env python
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from config import load_config, load_model_paths
from utils import UIL_ROOT, ensure_within_uil, setup_uil_environment

DEFAULT_MODELS_ROOT = UIL_ROOT / "Models"
HMM_HF_MODELS = {
    "bert-base-uncased": "bert-base-uncased",
    "clip-vit-base-patch32": "openai/clip-vit-base-patch32",
    "vivit-b-16x2-kinetics400": "google/vivit-b-16x2-kinetics400",
}
RESNET101_URL = "https://download.pytorch.org/whl/hub/checkpoints/resnet101-cd907fc2.pth"


def _ensure_disk_space(target_dir: Path, minimum_free_gb: float) -> None:
    ensure_within_uil(target_dir).mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(target_dir).free / (1024**3)
    if free < minimum_free_gb:
        raise RuntimeError(f"磁盘空间不足: {target_dir} 仅剩 {free:.2f} GiB (< {minimum_free_gb:.2f} GiB)")


def _download_hf(repo_id: str, local_dir: Path, models_root: Path, force: bool) -> None:
    ensure_within_uil(local_dir).mkdir(parents=True, exist_ok=True)
    cache_dir = ensure_within_uil(models_root / ".cache" / "huggingface")
    cache_dir.mkdir(parents=True, exist_ok=True)
    if not force and any(local_dir.iterdir()):
        print(f"[✓] 已存在，跳过: {local_dir}")
        return
    from huggingface_hub import snapshot_download
    print(f"[*] 下载 HuggingFace 模型: {repo_id} -> {local_dir}")
    snapshot_download(repo_id=repo_id, local_dir=str(local_dir), local_dir_use_symlinks=False, force_download=force, cache_dir=str(cache_dir))


def _download_resnet(target_file: Path, force: bool) -> None:
    import torch
    ensure_within_uil(target_file).parent.mkdir(parents=True, exist_ok=True)
    if force and target_file.exists():
        target_file.unlink()
    if not target_file.is_file():
        print(f"[*] 下载 ResNet101 权重 -> {target_file}")
        torch.hub.download_url_to_file(RESNET101_URL, str(target_file), progress=True)
    else:
        print(f"[✓] 已存在，跳过: {target_file}")


def main() -> None:
    setup_uil_environment()
    parser = argparse.ArgumentParser(description="下载所需预训练模型到 UIL/Models")
    parser.add_argument("--config", type=str, default=None, help="YAML 配置文件路径")
    parser.add_argument("--model-id", type=str, default=None, help="HuggingFace 模型 ID")
    parser.add_argument("--local-dir", type=str, default=None, help="目标目录")
    parser.add_argument("--models-root", type=str, default=str(DEFAULT_MODELS_ROOT), help="Models 根目录")
    parser.add_argument("--minimum-free-gb", type=float, default=5.0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    models_root = ensure_within_uil(Path(args.models_root).resolve())
    _ensure_disk_space(models_root, args.minimum_free_gb)

    if args.model_id:
        dest = ensure_within_uil(Path(args.local_dir).resolve() if args.local_dir else models_root / Path(args.model_id).name)
        if "resnet101" in args.model_id.lower():
            _download_resnet(models_root / "resnet101-imagenet1k-v2" / "resnet101-cd907fc2.pth", args.force)
        else:
            _download_hf(args.model_id, dest, models_root, args.force)
        return

    targets: dict[str, Path] = {}
    if args.config:
        model_paths = load_model_paths(load_config(args.config))
        for p in model_paths.values():
            targets[p.name] = p
    else:
        targets = {name: models_root / name for name in HMM_HF_MODELS}
        targets["resnet101-cd907fc2.pth"] = models_root / "resnet101-imagenet1k-v2" / "resnet101-cd907fc2.pth"

    for name, path in targets.items():
        if name.endswith(".pth"):
            _download_resnet(path, args.force)
        elif name in HMM_HF_MODELS:
            _download_hf(HMM_HF_MODELS[name], path, models_root, args.force)
    print("[✓] 全部模型准备完成。")


if __name__ == "__main__":
    main()
