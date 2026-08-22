#!/usr/bin/env python
"""用跨语言同义词对（你好/hello）检测 MLM 文本编码器的表示质量。

直接回答：XLM-R 的跨语言对齐是否生效；对照 BERT（纯英文模型，中文会 OOV）。

用法（登录节点即可，单模型 ~1GB 内存）：
    python scripts/test_token_similarity.py
"""
from __future__ import annotations

import gc
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

MODEL_ROOT = Path("/public/home/robertchen/tlx20254227039/UIL/Models")

SENTENCES = [
    # 跨语言同义对 1
    "技术的真正价值不在于取代人类的思考，而在于拓展人类认知与创造力的边界。",
    "The true value of technology lies not in replacing human thought, but in expanding the boundaries of human cognition and creativity.",
    # 跨语言同义对 2
    "当面对复杂且不确定的挑战时，清晰的沟通与敏捷的执行力往往比完美的计划更有效。",
    "When facing complex and uncertain challenges, clear communication and agile execution are often far more effective than a flawless plan.",
]


def encode(path: Path, sentences: list[str]) -> torch.Tensor:
    tokenizer = AutoTokenizer.from_pretrained(str(path))
    model = AutoModel.from_pretrained(str(path))
    model.eval()
    with torch.no_grad():
        enc = tokenizer(sentences, padding=True, truncation=True, max_length=64, return_tensors="pt")
        out = model(**enc)
        vecs = torch.nn.functional.normalize(out.last_hidden_state[:, 0], dim=-1)  # CLS
    del model, tokenizer, out
    gc.collect()
    return vecs


def report(name: str, path: Path) -> None:
    print(f"=== {name} ({path.name}) ===")
    vecs = encode(path, SENTENCES)
    labels = ["中1", "英1", "中2", "英2"]
    # 对应翻译对: (中1,英1)=0-1  (中2,英2)=2-3；交叉对照: (中1,中2)=0-2 (英1,英2)=1-3
    pairs = [(0, 1, "中1~英1 翻译对"), (2, 3, "中2~英2 翻译对"),
             (0, 2, "中1~中2 不同句"), (1, 3, "英1~英2 不同句"),
             (0, 3, "中1~英2 交叉"), (1, 2, "英1~中2 交叉")]
    for i, j, tag in pairs:
        cos = float((vecs[i] * vecs[j]).sum())
        print(f"  cos({labels[i]}, {labels[j]}) = {cos:+.4f}   [{tag}]")
    print()


def main() -> None:
    report("XLM-R", MODEL_ROOT / "FacebookAI-xlm-roberta-base")
    report("BERT", MODEL_ROOT / "bert-base-uncased")


if __name__ == "__main__":
    main()
