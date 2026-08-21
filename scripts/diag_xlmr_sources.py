#!/usr/bin/env python
"""验证三个 XLM-R 权重来源中哪一个是正常可用的。

在 GPU 节点运行：
    python scripts/diag_xlmr_sources.py
"""

from __future__ import annotations

import gc
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

MODELS_ROOT = Path("/public/home/robertchen/tlx20254227039/UIL/Models")

SENTENCES = [
    "梁朝伟，中国香港男演员，香港电影金像奖影帝。",
    "周润发，1955年生于香港南丫岛，著名电影和电视演员。",
    "Tony Leung Chiu Wai was born in Hong Kong on 27 June 1962. He is a Hong Kong actor.",
    "Chow Yun Fat is a charismatic, athletically built and energetic performer.",
    "今天天气晴朗，我打算去公园散步，然后去超市买菜。",
    "Quantum computing is a rapidly advancing field that promises to solve problems beyond classical computers.",
]


def probe(label: str, model_path: Path) -> None:
    print(f"=== {label} ({model_path}) ===")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True)
    model.eval()
    with torch.no_grad():
        encodings = tokenizer(
            SENTENCES, padding=True, truncation=True, max_length=512, return_tensors="pt"
        )
        output = model(**encodings).last_hidden_state
        attention_mask = encodings["attention_mask"].unsqueeze(-1).float()
        cls_vec = torch.nn.functional.normalize(output[:, 0], dim=-1)
        mean_vec = torch.nn.functional.normalize(
            (output * attention_mask).sum(1) / attention_mask.sum(1), dim=-1
        )
        for name, vec in (("CLS", cls_vec), ("mean", mean_vec)):
            cos_vals = [
                float(vec[i] @ vec[j])
                for i in range(len(SENTENCES))
                for j in range(i + 1, len(SENTENCES))
            ]
            print(f"  [{name:>4}] 余弦 min={min(cos_vals):+.4f} max={max(cos_vals):+.4f}")
        weights = list(model.parameters())
        print(
            f"  weight check: first_norm={float(weights[0].norm()):.3f} "
            f"last_norm={float(weights[-1].norm()):.3f} nan={sum(torch.isnan(w).sum().item() for w in weights)}"
        )
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    probe("xlm-roberta-base (坏目录, manifest 当前指向)", MODELS_ROOT / "xlm-roberta-base")
    probe("xlm-roberta-base (官方软链副本)", MODELS_ROOT / "xlm-roberta-base-facebookai-e73636d4")
    probe("xlm-roberta-large (无官方对照)", MODELS_ROOT / "xlm-roberta-large-facebookai")


if __name__ == "__main__":
    main()