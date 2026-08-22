#!/usr/bin/env python
"""下载 XLM-R + M-CLIP 配置所需模型。

文本单模态：FacebookAI/xlm-roberta-base
文本塔：M-CLIP/XLM-Roberta-Large-Vit-B-32（XLM-R-Large + LinearTransformation）
视觉塔：OpenAI CLIP ViT-B/32（与 BERT + CLIP 配置共享）
共享视觉模型：ResNet-101、ViViT-B/16x2
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import requests
from tqdm import tqdm

from download_models import MANIFEST_ROOT, MODELS_ROOT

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
        "FacebookAI-xlm-roberta-base",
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
        "FacebookAI-xlm-roberta-large",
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

    # 共享视觉模型由 BERT + CLIP 下载脚本先准备。
    bert_clip_manifest_path = MANIFEST_ROOT / "bert_clip.json"
    if bert_clip_manifest_path.is_file():
        bert_clip_manifest = json.loads(bert_clip_manifest_path.read_text(encoding="utf-8"))
        vivit_path = bert_clip_manifest["vivit"]["path"]
        clip_vit_b32_path = bert_clip_manifest["clip_text_video"]["path"]
        resnet_path = bert_clip_manifest["resnet101_weights"]["path"]
    else:
        raise FileNotFoundError(
            f"缺少 BERT + CLIP 模型清单 {bert_clip_manifest_path}，"
            "请先运行 python scripts/download_models.py"
        )

    manifest = {
        "xlmr": {
            "identifier": "FacebookAI/xlm-roberta-base",
            "path": str(xlmr.resolve()),
        },
        "xlmr_large": {
            "identifier": "FacebookAI/xlm-roberta-large",
            "path": str(xlmr_large.resolve()),
        },
        "mclip": {
            "identifier": "M-CLIP/XLM-Roberta-Large-Vit-B-32",
            "path": str(mclip.resolve()),
        },
        "vivit": {"identifier": "google/vivit-b-16x2-kinetics400", "path": vivit_path},
        "clip_text_image": {"identifier": "ViT-B-32/openai", "path": clip_vit_b32_path},
        "clip_text_video": {"identifier": "ViT-B-32/openai", "path": clip_vit_b32_path},
        "resnet101_weights": {"identifier": "IMAGENET1K_V2", "path": resnet_path},
    }
    MANIFEST_ROOT.mkdir(parents=True, exist_ok=True)
    manifest_path = MANIFEST_ROOT / "xlmr_mclip.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"XLM-R + M-CLIP 模型下载完成，清单：{manifest_path}")


if __name__ == "__main__":
    main()
