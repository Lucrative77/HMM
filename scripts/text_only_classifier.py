#!/usr/bin/env python
"""仅用文本余弦做二分类：量化不同文本表示的 sep 对应的实际分类能力。

对比三个特征源（同一对 val/test pairs）：
1. HDI-HMC2 微调 XLM-R 文本（sep≈+0.0505）
2. HMM 缓存 CLIP 文本 clip_ti_text（sep≈+0.056）
3. HMM 缓存死 text（sep≈+0.003，对照底线）

方法：对每个 actor 聚合出一个向量（全窗口/全段均值 → L2 归一化），
pairs 余弦 → 网格搜索最优阈值（按 val F1）→ 报 test F1。

用法（登录节点即可，~2 分钟）：
    python scripts/text_only_classifier.py
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import torch

UIL = Path("/public/home/robertchen/tlx20254227039/UIL")
PAIRS = UIL / "Dataset/douban-imdb/pairs"
HMC2 = UIL / "HDI-HMC2/cache/text_features"
HMM_CACHE = UIL / "HMM/processed/douban-imdb/bert&clip/features/actors"


def load_pairs(split: str) -> list[dict]:
    return [json.loads(l) for l in (PAIRS / f"{split}.jsonl").open()]


def aggr_mean(vecs: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(vecs.mean(0), dim=0)


def load_hmc2_text() -> dict[str, torch.Tensor]:
    feats = {}
    for fp in glob.glob(str(HMC2 / "*.pt")):
        q = torch.load(fp, map_location="cpu", weights_only=True)
        if not q["text_available"]:
            continue
        segs = torch.cat([q["intro_features"], q["award_features"]], dim=0)
        feats[q["actor_id"]] = aggr_mean(segs)
    print(f"  HDI-HMC2 微调XLM-R文本: {len(feats)} actors")
    return feats


def load_hmm_cache_feat(key: str) -> dict[str, torch.Tensor]:
    feats = {}
    for fp in glob.glob(str(HMM_CACHE / "*.pt")):
        a = torch.load(fp, map_location="cpu", weights_only=True)
        feats[a["actor_id"]] = aggr_mean(a["features"][key])
    print(f"  HMM缓存[{key}]: {len(feats)} actors")
    return feats


def cosines(feats: dict[str, torch.Tensor], pairs: list[dict]) -> tuple[list[float], list[int]]:
    scores, labels = [], []
    for p in pairs:
        scores.append(float((feats[p["id1"]] * feats[p["id2"]]).sum()))
        labels.append(p["label"])
    return scores, labels


def best_threshold(scores: list[float], labels: list[int]) -> tuple[float, dict]:
    best_t, best_m = 0.5, None
    for t in torch.linspace(0.3, 0.999, 140):
        tp = sum(1 for s, l in zip(scores, labels, strict=True) if s >= t and l == 1)
        fp = sum(1 for s, l in zip(scores, labels, strict=True) if s >= t and l == 0)
        fn = sum(1 for s, l in zip(scores, labels, strict=True) if s < t and l == 1)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        if best_m is None or f1 > best_m["f1"]:
            best_t, best_m = float(t), {"f1": f1, "prec": prec, "rec": rec, "acc": (tp + len(labels) - fp - fn) / len(labels)}
    return best_t, best_m


def evaluate(name: str, feats: dict[str, torch.Tensor]) -> None:
    val_pairs, test_pairs = load_pairs("val"), load_pairs("test")
    val_s, val_l = cosines(feats, val_pairs)
    test_s, test_l = cosines(feats, test_pairs)
    t, vm = best_threshold(val_s, val_l)
    tp = sum(1 for s, l in zip(test_s, test_l, strict=True) if s >= t and l == 1)
    fp = sum(1 for s, l in zip(test_s, test_l, strict=True) if s >= t and l == 0)
    fn = sum(1 for s, l in zip(test_s, test_l, strict=True) if s < t and l == 1)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    print(f"  {name}")
    print(f"    val 最佳阈值={t:.3f} → val F1={vm['f1']:.3f} (P={vm['prec']:.3f} R={vm['rec']:.3f} Acc={vm['acc']:.3f})")
    print(f"    test 同阈值     → test F1={f1:.3f} (P={prec:.3f} R={rec:.3f})")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=("hmc2", "clip", "dead"), default="hmc2")
    args = parser.parse_args()

    print("=== 仅文本余弦二分类（阈值按 val 选，报 test）===")
    if args.source == "hmc2":
        evaluate("HDI-HMC2 微调XLM-R (sep≈+0.0505)", load_hmc2_text())
    elif args.source == "clip":
        evaluate("CLIP 文本 clip_ti_text (sep≈+0.056)", load_hmm_cache_feat("clip_ti_text"))
    else:
        evaluate("死 text (sep≈+0.003)", load_hmm_cache_feat("text"))


if __name__ == "__main__":
    main()
