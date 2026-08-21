#!/usr/bin/env python
"""验证 XLM-R 文本特征各向异性塌缩 + BERT-whitening 白化矫正是否有效。

背景：MLM 预训练模型（XLM-R/mBERT）的原始句向量呈各向异性分布，
全部句子聚集在狭窄锥体内，任意两句余弦都接近 1，导致身份链接文本
特征失效。BERT-whitening（论文 "On the Sentence Embeddings from
Pre-trained Language Models"）通过对全量特征做均值移除 + 协方差白化，
将分布拉回各向同性，是无需下载模型、无需微调的标准矫正手段。

在 GPU 节点运行（登录节点会 OOM）：
    python scripts/exp_whiten_xlmr.py \
        --text-model-path /public/home/robertchen/tlx20254227039/UIL/Models/xlm-roberta-base-facebookai-e73636d4

输出 val+test 正负对 text 余弦可分性在三种处理下的对比：
    原始 / 仅去均值 / 白化
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
from pathlib import Path

import torch
import torch.nn.functional as functional
from tqdm import tqdm

from hmm.config import data_path, load_config
from hmm.data.actor_dataset import load_actor_repository
from hmm.models.text_encoder import TextEncoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="XLM-R 各向异性白化实验")
    parser.add_argument("--config", default="configs/hmm_crosslingual_low_vram.yaml")
    parser.add_argument("--text-model-path", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-actors", type=int, default=None, help="调试用：最多编码前 N 个 actor")
    return parser.parse_args()


def build_text_encoder(config: dict, model_path: str) -> TextEncoder:
    section = config["models"]["xlmr"]
    return TextEncoder(
        model_path,
        max_length=int(section["max_length"]),
        window_stride=int(section.get("window_stride", 384)),
        trainable=False,
        gradient_checkpointing=False,
        pooling="cls",
    )


def encode_actor_text(encoder: TextEncoder, texts: list[str], batch_size: int, device: torch.device) -> torch.Tensor:
    with torch.no_grad():
        encoded = encoder(texts, batch_size)
    if encoded.numel() == 0:
        return torch.zeros((0, encoder.output_dim), device="cpu")
    return encoded.detach().cpu()


def load_pairs(config: dict) -> list[tuple[str, str, int]]:
    pairs: list[tuple[str, str, int]] = []
    for key in ("val_pairs", "test_pairs"):
        with data_path(config, key).open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                pairs.append((item["id1"], item["id2"], int(item["label"])))
    return pairs


def separability(actor_vec: dict[str, torch.Tensor], pairs: list[tuple[str, str, int]]) -> tuple[float, float, float]:
    positive = [float(actor_vec[a].flatten() @ actor_vec[b].flatten()) for a, b, label in pairs if label == 1]
    negative = [float(actor_vec[a].flatten() @ actor_vec[b].flatten()) for a, b, label in pairs if label == 0]
    mean_pos, mean_neg = statistics.mean(positive), statistics.mean(negative)
    return mean_pos, mean_neg, mean_pos - mean_neg


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    config = load_config(args.config)
    device = torch.device(args.device)

    pairs = load_pairs(config)
    needed = {actor_id for a, b, _ in pairs for actor_id in (a, b)}
    actors = load_actor_repository(config, verify_images=False)
    actor_ids = [aid for aid in actors.ids() if aid in needed]
    if args.max_actors:
        actor_ids = actor_ids[: args.max_actors]
    logging.info("编码 %d 个 actor（val+test 涉及，共 %d）", len(actor_ids), len(needed))

    encoder = build_text_encoder(config, args.text_model_path).to(device)
    encoder.eval()
    batch_size = int(config["model"]["encoder_batch_size"]["text"])
    logging.info("text_encoder=%s pooling=%s dim=%d", Path(args.text_model_path).name, encoder.pooling_used, encoder.output_dim)

    unit_vectors: list[torch.Tensor] = []
    actor_vec: dict[str, torch.Tensor] = {}
    for actor_id in tqdm(actor_ids, desc="encoding"):
        record = actors[actor_id]
        vecs = encode_actor_text(encoder, list(record.text_units), batch_size, device)
        if vecs.numel() == 0:
            actor_vec[actor_id] = None
            continue
        unit_vectors.append(vecs)
        actor_vec[actor_id] = vecs.mean(0, keepdim=True)
    del encoder
    torch.cuda.empty_cache()

    missing = [aid for aid, vec in actor_vec.items() if vec is None]
    pairs_valid = [p for p in pairs if p[0] in actor_vec and p[1] in actor_vec and actor_vec[p[0]] is not None and actor_vec[p[1]] is not None]
    if missing:
        logging.warning("%d 个 actor 无文本，已排除对应 pair", len(missing))

    base = {aid: functional.normalize(vec, dim=-1) for aid, vec in actor_vec.items() if vec is not None}
    mean_pos, mean_neg, gap = separability(base, pairs_valid)
    print(f"[原始   ] 正对 {mean_pos:+.3f} | 负对 {mean_neg:+.3f} | 均值差 {gap:+.3f}")

    centered = {aid: functional.normalize(vec - base_mean(actor_vec), dim=-1) for aid, vec in actor_vec.items() if vec is not None}
    mean_pos, mean_neg, gap = separability(centered, pairs_valid)
    print(f"[去均值 ] 正对 {mean_pos:+.3f} | 负对 {mean_neg:+.3f} | 均值差 {gap:+.3f}")

    whitened = whiten(actor_vec)
    whitened_norm = {aid: functional.normalize(vec, dim=-1) for aid, vec in whitened.items() if vec is not None}
    mean_pos, mean_neg, gap = separability(whitened_norm, pairs_valid)
    print(f"[白化   ] 正对 {mean_pos:+.3f} | 负对 {mean_neg:+.3f} | 均值差 {gap:+.3f}")
    print("（均值差越大越好；若白化后显著大于原始，说明矫正有效，可集成进重编码）")


def base_mean(actor_vec: dict[str, torch.Tensor]) -> torch.Tensor:
    vectors = [vec for vec in actor_vec.values() if vec is not None]
    return torch.cat(vectors, dim=0).mean(0, keepdim=True)


def whiten(actor_vec: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    vectors = [vec for vec in actor_vec.values() if vec is not None]
    X = torch.cat(vectors, dim=0)
    mu = X.mean(0, keepdim=True)
    Xc = X - mu
    cov = (Xc.t() @ Xc) / max(1, Xc.shape[0] - 1)
    eigenvalues, eigenvectors = torch.linalg.eigh(cov)
    epsilon = eigenvalues.max() * 1.0e-4
    eigenvalues = eigenvalues.clamp_min(epsilon)
    transform = eigenvectors @ torch.diag(1.0 / torch.sqrt(eigenvalues)) @ eigenvectors.t()
    return {aid: (vec - mu) @ transform for aid, vec in actor_vec.items() if vec is not None}


if __name__ == "__main__":
    main()