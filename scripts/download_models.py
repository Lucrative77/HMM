#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import open_clip
import requests
import torch
from tqdm import tqdm
from torchvision.models import ResNet101_Weights

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_ROOT = PROJECT_ROOT.parent / "Models"
MANIFEST_ROOT = MODELS_ROOT / "manifests"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="下载 BERT + CLIP 配置所需预训练模型")
    parser.add_argument("--minimum-free-gb", type=float, default=8.0)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def ensure_disk_space(minimum_free_gb: float) -> None:
    MODELS_ROOT.mkdir(parents=True, exist_ok=True)
    MANIFEST_ROOT.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(MODELS_ROOT).free / (1024**3)
    if free < minimum_free_gb:
        raise RuntimeError(
            f"模型下载已停止：{MODELS_ROOT} 仅剩 {free:.2f} GiB，低于要求的 {minimum_free_gb:.2f} GiB。"
            "未删除或移动任何文件。"
        )


def _stream_download(url: str, target: Path, force: bool) -> None:
    if target.is_file() and target.stat().st_size > 0 and not force:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    with requests.get(url, stream=True, timeout=(30, 300), allow_redirects=True) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        with temporary.open("wb") as handle, tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            desc=target.name,
        ) as progress:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
                    progress.update(len(chunk))
    temporary.replace(target)


def download_huggingface(
    repo_id: str,
    directory_name: str,
    filenames: tuple[str, ...],
    force: bool,
) -> Path:
    target = MODELS_ROOT / directory_name
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    for filename in filenames:
        url = f"{endpoint}/{repo_id}/resolve/main/{filename}"
        _stream_download(url, target / filename, force)
    return target


def download_openclip(architecture: str, pretrained: str, directory_name: str, force: bool) -> Path:
    target = MODELS_ROOT / directory_name
    target.mkdir(parents=True, exist_ok=True)
    config = open_clip.get_pretrained_cfg(architecture, pretrained)
    if not config or not config.get("url"):
        raise RuntimeError(f"OpenCLIP {architecture}/{pretrained} 没有可下载 URL")
    filename = Path(config["url"]).name
    checkpoint = target / filename
    if force and checkpoint.exists():
        checkpoint.unlink()
    if not checkpoint.is_file():
        downloaded = Path(open_clip.download_pretrained_from_url(config["url"], cache_dir=str(target)))
        if downloaded.resolve() != checkpoint.resolve():
            checkpoint = downloaded
    return checkpoint


def download_resnet101(force: bool) -> Path:
    url = ResNet101_Weights.IMAGENET1K_V2.url
    target = MODELS_ROOT / "resnet101-imagenet1k-v2" / Path(url).name
    target.parent.mkdir(parents=True, exist_ok=True)
    if force and target.exists():
        target.unlink()
    if not target.is_file():
        torch.hub.download_url_to_file(url, target, progress=True)
    return target


def main() -> None:
    args = parse_args()
    ensure_disk_space(args.minimum_free_gb)
    bert = download_huggingface(
        "bert-base-uncased",
        "bert-base-uncased",
        ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "vocab.txt"),
        args.force,
    )
    vivit = download_huggingface(
        "google/vivit-b-16x2-kinetics400",
        "google-vivit-b-16x2-kinetics400",
        ("config.json", "preprocessor_config.json", "pytorch_model.bin"),
        args.force,
    )
    clip_ti = download_openclip("RN101", "openai", "openclip-rn101-openai", args.force)
    clip_tv = download_openclip("ViT-B-32", "openai", "openclip-vit-b-32-openai", args.force)
    resnet = download_resnet101(args.force)
    manifest = {
        "bert": {"identifier": "bert-base-uncased", "path": str(bert.resolve())},
        "vivit": {"identifier": "google/vivit-b-16x2-kinetics400", "path": str(vivit.resolve())},
        "clip_text_image": {"identifier": "RN101/openai", "path": str(clip_ti.resolve())},
        "clip_text_video": {"identifier": "ViT-B-32/openai", "path": str(clip_tv.resolve())},
        "resnet101_weights": {"identifier": "IMAGENET1K_V2", "path": str(resnet.resolve())},
    }
    manifest_path = MANIFEST_ROOT / "bert_clip.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    print(f"模型下载完成，清单：{manifest_path}")


if __name__ == "__main__":
    main()
