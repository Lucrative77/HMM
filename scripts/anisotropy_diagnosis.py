#!/usr/bin/env python
"""量化"句子向量挤成一团"的程度：各向异性诊断。

对一组句子向量计算：
1. mean_norm = ||mean(v_i)|| —— 全为 1 说明所有向量共线（完全挤在一起）；接近 0 说明方向均匀铺开
2. 奇异值谱 —— 第一奇异值占比接近 100% 说明所有信息集中在一个方向上

对照对象：
- XLM-R / BERT：现场编码一组中英混合、语义多样的句子（登录节点可直接跑）
- CLIP 文本塔：直接取 HMM 缓存里现成的 clip_ti_text（3008 actor 特征，零成本对照）

用法：
    python scripts/anisotropy_diagnosis.py
"""
from __future__ import annotations

import gc
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

MODEL_ROOT = Path("/public/home/robertchen/tlx20254227039/UIL/Models")
HMM_CACHE = Path("/public/home/robertchen/tlx20254227039/UIL/HMM/processed/douban-imdb/bert&clip/features/actors")

SENTENCES = [
    # 故意混合主题，确保内容有区分度
    "技术的真正价值不在于取代人类的思考，而在于拓展人类认知与创造力的边界。",
    "The true value of technology lies not in replacing human thought, but in expanding the boundaries of human cognition and creativity.",
    "当面对复杂且不确定的挑战时，清晰的沟通与敏捷的执行力往往比完美的计划更有效。",
    "When facing complex and uncertain challenges, clear communication and agile execution are often far more effective than a flawless plan.",
    "这家餐厅的招牌菜是红烧肉，配米饭非常好吃。",
    "The signature dish of this restaurant is braised pork, which tastes great with rice.",
    "他每天早上六点起床跑步，坚持了十年。",
    "He gets up at six every morning and goes jogging, and has kept it up for ten years.",
    "这部电影的摄影和配乐都很出色，但剧情略显拖沓。",
    "The cinematography and soundtrack of this film are excellent, but the plot is a bit slow.",
    "人工智能在医疗影像诊断中的应用越来越广泛。",
    "The application of artificial intelligence in medical imaging diagnosis is becoming increasingly widespread.",
    "昨天的足球比赛在最后时刻打入了制胜一球。",
    "Yesterday's football match saw a winning goal scored in the final moments.",
    "她喜欢在周末去图书馆看书，那里很安静。",
    "She likes to go to the library on weekends to read, because it is very quiet there.",
    "随着全球气候变化，极端天气事件越来越频繁。",
    "As global climate changes, extreme weather events are becoming more frequent.",
    "他正在准备下周的论文答辩，压力很大。",
    "He is preparing for his thesis defense next week and is under a lot of pressure.",
]


def encode_cls(path: Path) -> torch.Tensor:
    tokenizer = AutoTokenizer.from_pretrained(str(path))
    model = AutoModel.from_pretrained(str(path))
    model.eval()
    with torch.no_grad():
        enc = tokenizer(SENTENCES, padding=True, truncation=True, max_length=128, return_tensors="pt")
        out = model(**enc)
        vecs = out.last_hidden_state[:, 0].float()  # CLS，不做归一化（看原始几何）
    del model, tokenizer, out
    gc.collect()
    return vecs


def clip_text_from_cache(n_actors: int = 600) -> torch.Tensor:
    """取 HMM 缓存中每个 actor 第一个窗口的 clip_ti_text 向量。"""
    vecs = []
    for fp in sorted(HMM_CACHE.glob("*.pt"))[:n_actors]:
        a = torch.load(fp, map_location="cpu", weights_only=True)
        v = a["features"]["clip_ti_text"][0].float()  # 第一个窗口
        vecs.append(v)
        del a
    return torch.stack(vecs)


def diagnose(name: str, vecs: torch.Tensor) -> None:
    # 各向异性核心指标：全部向量共有的"平均方向"（mean vector）的范数。
    # 各向异性：所有向量共享一个巨大且几乎不变的成分 → mean vector 范数接近向量长度本身；
    # 各向同性：方向均匀铺开 → mean vector 相互抵消，范数远小于向量长度。
    vec_norm = torch.norm(vecs, dim=1).mean().item()
    mean_norm = torch.norm(vecs.mean(0)).item()
    # 去均值后看剩余结构：若第一奇异值仍占绝对主导，说明所有差异仍挤在一个方向上
    centered = vecs - vecs.mean(0, keepdim=True)
    sv = torch.linalg.svdvals(centered)
    energy = (sv**2).sum()
    top1 = (sv[0] ** 2 / energy).item()
    top5 = ((sv[:5] ** 2).sum() / energy).item()
    print(f"{name:>10} | dim={vecs.shape[1]:>4} | 向量平均长度={vec_norm:.2f} | 均值向量范数={mean_norm:.2f} "
          f"| 第一奇异值占比={top1:.1%} | 前5奇异值占比={top5:.1%}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--which", choices=("xlmr", "bert", "clip"), default="xlmr")
    args = parser.parse_args()

    if args.which == "xlmr":
        diagnose("XLM-R", encode_cls(MODEL_ROOT / "xlm-roberta-base"))
    elif args.which == "bert":
        diagnose("BERT", encode_cls(MODEL_ROOT / "bert-base-uncased"))
    else:
        diagnose("CLIP文本塔", clip_text_from_cache())


if __name__ == "__main__":
    main()
