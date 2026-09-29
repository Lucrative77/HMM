#!/usr/bin/env python
"""仅重编码 actor 缓存中的 text 单模态特征，图像/视频/CLIP 特征全部复用。

用法（GPU 节点内）：
  方法一 BERT+CLIP（text 用 bert-base-uncased，维度不变 768，中文全 UNK 使文本失效）：
    python scripts/reencode_text.py --config 'configs/douban-imdb/bert&clip.yaml' \
        --text-model-path /public/home/robertchen/tlx20254227039/UIL/Models/bert-base-uncased \
        --cache-dir 'processed/douban-imdb/bert&clip/features'

  方法二 XLM-R+M-CLIP（模型族 = xlm-roberta-base 单模态文本塔 + M-CLIP 跨模态塔；
  跨语言场景文本用 XLM-R 编码；bert-base-multilingual-cased 编码的旧缓存需重写）：
    python scripts/reencode_text.py --config 'configs/douban-imdb/xlm-r&m-clip.yaml' \
        --text-model-path /public/home/robertchen/tlx20254227039/UIL/Models/xlm-roberta-base \
        --whiten

  先小规模验证新文本特征质量（不写缓存）：
    python scripts/reencode_text.py --config 'configs/douban-imdb/xlm-r&m-clip.yaml' \
        --text-model-path /public/home/robertchen/tlx20254227039/UIL/Models/xlm-roberta-base \
        --dry-run --limit 8

  方法三 multilingual BERT+M-CLIP：
    python scripts/reencode_text.py \
        --config 'configs/douban-imdb/bert-base-multilingual-cased&m-clip.yaml' \
        --text-model-path /public/home/robertchen/tlx20254227039/UIL/Models/bert-base-multilingual-cased

输出：
  - 逐 actor 重写缓存文件，只替换 features.text；
  - --whiten 时先全量编码统计 BERT-whitening 变换（μ、协方差），再对全部 text 窗口
    应用线性变换 (x - μ)W 后写缓存，消除 MLM 句向量的各向异性塌缩；
  - 更新 metadata.json 的 dimensions.text 与 text_model 字段；
  - 打印 val+test 正负对的 text 余弦可分性报告，用于确认重编码是否有效。
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics as statistics
from pathlib import Path

import torch
import torch.nn.functional as functional
from tqdm import tqdm

from utils.config import data_path, load_config
from data.actor_dataset import load_actor_repository
from features.cache import FeatureCacheStore
from models.text_encoder import TextEncoder
from utils.reproducibility import seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="只重编码缓存中的 text 特征，其余模态复用")
    parser.add_argument("--config", required=True)
    parser.add_argument("--text-model-path", required=True)
    parser.add_argument("--text-model-name", default=None, help="写入 metadata 的模型标识，默认取路径目录名")
    parser.add_argument("--cache-dir", default=None, help="默认使用配置中的 feature cache_dir")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 个 actor")
    parser.add_argument("--dry-run", action="store_true", help="只编码并打印余弦矩阵，不写缓存")
    parser.add_argument(
        "--whiten",
        action="store_true",
        help="对 text 特征做 BERT-whitening（编码两遍：先统计全量均值/协方差，再变换写缓存）",
    )
    parser.add_argument("--dataset-root")
    return parser.parse_args()


def build_text_encoder(config: dict, model_path: str) -> TextEncoder:
    mode = str(config["project"]["mode"])
    section = config["models"]["xlmr" if mode == "xlmr_mclip" else "bert"]
    return TextEncoder(
        model_path,
        max_length=int(section["max_length"]),
        window_stride=int(section.get("window_stride", 384)),
        trainable=False,
        gradient_checkpointing=False,
        pooling=str(section.get("pooling", "cls")),
    )


def encode_actor_text(encoder: TextEncoder, texts: list[str], batch_size: int, device: torch.device) -> torch.Tensor:
    with torch.no_grad():
        encoded = encoder(texts, batch_size)  # (N, dim)
    if encoded.numel() == 0:
        return torch.zeros((0, encoder.output_dim), device="cpu")
    return encoded.detach().cpu()


def compute_whitening(actor_means: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """BERT-whitening：由 actor 级平均向量估计 μ 与白化变换 W = U Λ^-1/2 U^T。

    论文 "On the Sentence Embeddings from Pre-trained Language Models"（EMNLP 2020）。
    MLM 预训练句向量各向异性（所有句子聚在狭窄锥体内，余弦天然 ~0.99），
    该线性变换将分布拉回各向同性，恢复判别信息。
    """
    matrix = torch.cat(actor_means, dim=0)  # (N, dim)
    mu = matrix.mean(0, keepdim=True)
    centered = matrix - mu
    covariance = (centered.t() @ centered) / max(1, centered.shape[0] - 1)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    epsilon = eigenvalues.max() * 1.0e-4
    transform = (
        eigenvectors @ torch.diag(1.0 / torch.sqrt(eigenvalues.clamp_min(epsilon))) @ eigenvectors.t()
    )
    return mu, transform


def apply_whitening(vectors: torch.Tensor, mu: torch.Tensor, transform: torch.Tensor) -> torch.Tensor:
    return (vectors - mu) @ transform


def print_cosine_matrix(vectors: dict[str, torch.Tensor]) -> None:
    ids = sorted(vectors)
    print("text 特征余弦矩阵（由当前配置读取的人物 ID）:")
    print("         " + " ".join(f"{i[-8:]:>9}" for i in ids))
    for a in ids:
        row = " ".join(f"{(vectors[a].flatten() @ vectors[b].flatten()).item():+.3f}" for b in ids)
        print(f"{a[-8:]:>9} " + row)


def report_text_separability(store: FeatureCacheStore, config: dict) -> None:
    pairs: list[tuple[str, str, int]] = []
    for key in ("val_pairs", "test_pairs"):
        with data_path(config, key).open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                pairs.append((item["id1"], item["id2"], int(item["label"])))
    needed = {actor_id for a, b, _ in pairs for actor_id in (a, b)}
    text_vec: dict[str, torch.Tensor] = {}
    for actor_id in needed:
        payload = torch.load(store.actor_path(actor_id), map_location="cpu", weights_only=False)
        features = payload["features"]["text"]
        vector = functional.normalize(features.mean(0, keepdim=True), dim=-1)
        text_vec[actor_id] = vector
    positive = [float(text_vec[a].flatten() @ text_vec[b].flatten()) for a, b, label in pairs if label == 1]
    negative = [float(text_vec[a].flatten() @ text_vec[b].flatten()) for a, b, label in pairs if label == 0]
    mean_pos, mean_neg = statistics.mean(positive), statistics.mean(negative)
    print(
        "text 特征可分性报告: "
        f"正对 {mean_pos:+.3f}±{statistics.stdev(positive):.3f} | "
        f"负对 {mean_neg:+.3f}±{statistics.stdev(negative):.3f} | "
        f"均值差 {mean_pos - mean_neg:+.3f}"
    )
    print("（均值差越大，文本特征越有判别力；若差值接近 0 说明编码仍失效）")


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    config = load_config(args.config, dataset_root=args.dataset_root)
    requested = str(args.device)
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("重编码请求 CUDA，但当前进程看不到 GPU。请先执行 srun ... --gres=gpu:1")
    device = torch.device(requested)
    seed_everything(int(config["seed"]), True)

    cache_dir = Path(args.cache_dir or config["features"]["cache_dir"]).expanduser().resolve()
    expected_cache_dir = Path(config["features"]["cache_dir"]).resolve()
    if cache_dir != expected_cache_dir:
        raise ValueError(
            f"特征缓存必须与配置一一对应: 期望 {expected_cache_dir}，实际 {cache_dir}"
        )
    text_model_path = Path(args.text_model_path).expanduser().resolve()
    models_root = Path(config["models"]["root"]).resolve()
    try:
        text_model_path.relative_to(models_root)
    except ValueError as exc:
        raise ValueError(f"文本模型必须位于 UIL/Models: {text_model_path}") from exc
    if not text_model_path.exists():
        raise FileNotFoundError(f"文本模型路径不存在: {text_model_path}")
    store = FeatureCacheStore(cache_dir, expected_format=str(config["features"]["format"]))
    model_name = args.text_model_name or text_model_path.name

    encoder = build_text_encoder(config, str(text_model_path)).to(device)
    encoder.eval()
    batch_size = int(config["model"]["encoder_batch_size"]["text"])
    logging.info("text_encoder=%s pooling=%s dim=%d", model_name, encoder.pooling_used, encoder.output_dim)

    actors = load_actor_repository(config, verify_images=False)
    actor_ids = actors.ids()
    if args.limit:
        actor_ids = actor_ids[: args.limit]

    if args.dry_run and args.whiten:
        raise RuntimeError("--dry-run 与 --whiten 不能同时使用（白化需要全量统计）")

    if args.dry_run:
        vectors: dict[str, torch.Tensor] = {}
        for actor_id in tqdm(actor_ids, desc="dry-run encoding"):
            record = actors[actor_id]
            encoded = encode_actor_text(encoder, list(record.text_units), batch_size, device)
            vectors[actor_id] = functional.normalize(encoded.mean(0, keepdim=True), dim=-1)
        print_cosine_matrix(vectors)
        logging.info("dry-run 完成，未写入缓存。")
        return

    whitening_mu: torch.Tensor | None = None
    whitening_transform: torch.Tensor | None = None
    if args.whiten:
        means: list[torch.Tensor] = []
        for actor_id in tqdm(actor_ids, desc="pass1 encoding (whitening stats)"):
            record = actors[actor_id]
            encoded = encode_actor_text(encoder, list(record.text_units), batch_size, device)
            if encoded.numel():
                means.append(encoded.mean(0, keepdim=True))
        whitening_mu, whitening_transform = compute_whitening(means)
        logging.info(
            "白化统计完成: 样本=%d dim=%d", len(means), int(whitening_transform.shape[0])
        )

    for actor_id in tqdm(actor_ids, desc="re-encoding text"):
        record = actors[actor_id]
        cached = store.read_actor(record, torch.device("cpu"))
        features = dict(cached["features"])
        encoded = encode_actor_text(encoder, list(record.text_units), batch_size, device)
        if (
            encoded.numel()
            and whitening_mu is not None
            and whitening_transform is not None
        ):
            encoded = apply_whitening(encoded, whitening_mu, whitening_transform)
        features["text"] = encoded
        store.write_actor(record, features, {"padded_video_frames": cached["padded_video_frames"]})
    logging.info("text 特征重编码完成: %s (model=%s, text_dim=%d)", cache_dir, model_name, encoder.output_dim)

    metadata = store.read_metadata()
    metadata["dimensions"]["text"] = int(encoder.output_dim)
    metadata["text_model"] = {
        "identifier": model_name,
        "path": str(Path(args.text_model_path).resolve()),
        "whitened": args.whiten,
    }
    store.write_metadata(metadata)
    logging.info("metadata 已更新: dimensions.text=%d whitened=%s", encoder.output_dim, args.whiten)

    report_text_separability(store, config)


if __name__ == "__main__":
    main()
