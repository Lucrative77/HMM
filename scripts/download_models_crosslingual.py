#!/usr/bin/env python
"""下载 XLM-R + M-CLIP 与 mBERT + M-CLIP 配置所需共享模型。

文本单模态：FacebookAI/xlm-roberta-base
文本塔：M-CLIP/XLM-Roberta-Large-Vit-B-32（XLM-R-Large + LinearTransformation）
视觉塔：OpenAI CLIP ViT-B/32（与 BERT + CLIP 配置共享）
共享视觉模型：ResNet-101、ViViT-B/16x2
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import requests
from tqdm import tqdm

from download_models import MODELS_ROOT

TARGET_ROOT = MODELS_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="下载 XLM-R + M-CLIP 配置所需预训练模型")
    parser.add_argument("--minimum-free-gb", type=float, default=12.0)
    return parser.parse_args()


def ensure_disk_space(minimum_free_gb: float) -> None:
    TARGET_ROOT.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(MODELS_ROOT).free / (1024**3)
    if free < minimum_free_gb:
        raise RuntimeError(
            f"模型下载已停止：{MODELS_ROOT} 仅剩 {free:.2f} GiB，低于要求的 {minimum_free_gb:.2f} GiB。"
        )


def download_repo(repo_id: str, directory_name: str, filenames: tuple[str, ...]) -> Path:
    """逐个文件流式下载，与 download_models.py 相同，避免 snapshot_download
    对 307 相对路径重定向（/api/resolve-cache/...）的元数据校验误判。
    """
    target = TARGET_ROOT / directory_name
    target.mkdir(parents=True, exist_ok=True)
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    for filename in filenames:
        file_target = target / filename
        if file_target.is_file() and file_target.stat().st_size > 0:
            print(f"已存在，跳过: {filename}")
            continue
        url = f"{endpoint}/{repo_id}/resolve/main/{filename}"
        temporary = file_target.with_suffix(file_target.suffix + ".part")
        with requests.get(url, stream=True, timeout=(30, 600), allow_redirects=True) as response:
            if response.status_code == 404:
                print(f"仓库中不存在，跳过: {filename}")
                continue
            response.raise_for_status()
            total = int(response.headers.get("content-length", 0))
            with temporary.open("wb") as handle, tqdm(
                total=total,
                unit="B",
                unit_scale=True,
                desc=filename,
            ) as progress:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)
                        progress.update(len(chunk))
        temporary.replace(file_target)
    return target


def main() -> None:
    args = parse_args()
    ensure_disk_space(args.minimum_free_gb)

    xlmr = download_repo(
        "FacebookAI/xlm-roberta-base",
        "xlm-roberta-base",
        (
            "config.json",
            "model.safetensors",
            "pytorch_model.bin",
            "sentencepiece.bpe.model",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ),
    )
    xlmr_large = download_repo(
        "FacebookAI/xlm-roberta-large",
        "xlm-roberta-large-facebookai",
        (
            "config.json",
            "model.safetensors",
            "sentencepiece.bpe.model",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ),
    )
    mclip = download_repo(
        "M-CLIP/XLM-Roberta-Large-Vit-B-32",
        "M-CLIP-XLM-Roberta-Large-Vit-B-32",
        (
            "config.json",
            "pytorch_model.bin",
            "sentencepiece.bpe.model",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ),
    )

    # 共享视觉骨干由 BERT + CLIP 下载脚本先准备。
    shared_paths = (
        MODELS_ROOT / "vivit-b-16x2-kinetics400",
        MODELS_ROOT / "openclip-vit-b-32-openai" / "ViT-B-32.pt",
        MODELS_ROOT / "resnet101-imagenet1k-v2" / "resnet101-cd907fc2.pth",
    )
    missing = [path for path in shared_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "缺少共享视觉模型，请先运行 python scripts/download_models.py："
            + ", ".join(str(path) for path in missing)
        )
    print("XLM-R + M-CLIP 模型下载完成：")
    for path in (xlmr, xlmr_large, mclip):
        print(f"  {path.resolve()}")


if __name__ == "__main__":
    main()
