#!/usr/bin/env python
"""诊断 BERT/XLM-R 文本编码塌缩问题。

在 GPU 节点运行（登录节点会 OOM）：
    python scripts/diag_text_encoder.py

对每个模型打印：
  1. 分词统计（token 数、UNK 数量、前 8 个 token id）——验证中文是否被正确分词；
  2. 两条不同句子的 CLS 余弦——如果 ~1.0 说明模型输出塌缩，否则模型正常；
  3. 输出向量均值/标准差——全 0 或恒定的输出会暴露权重损坏。
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

MODELS_ROOT = Path("/public/home/robertchen/tlx20254227039/UIL/Models")

SENTENCES = [
    "梁朝伟，中国香港男演员。他是戛纳国际电影节最佳男演员奖和威尼斯国际电影节终身成就奖得主，也是香港电影金像奖影帝。",
    "周润发，广东宝安人，1955年5月18日生于香港南丫岛，为新界原居民，著名电影和电视演员，曾经三度获得金马奖最佳男主角。",
    "Tony Leung Chiu Wai was born in Hong Kong on 27 June 1962. He is a Hong Kong actor.",
    "Chow Yun Fat is a charismatic, athletically built and energetic performer. He was born on 18 May 1955.",
]


def probe(label: str, model_path: Path, sentences: list[str]) -> None:
    print(f"=== {label} ({model_path.name}) ===")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True)
    model.eval()
    with torch.no_grad():
        for text in sentences:
            ids = tokenizer.encode(text, add_special_tokens=False, truncation=False)
            unk = sum(1 for token_id in ids if token_id == tokenizer.unk_token_id)
            print(f"  tokens={len(ids):>5} unk={unk:>4} head={ids[:8]}")
        encodings = tokenizer(
            sentences, padding=True, truncation=True, max_length=512, return_tensors="pt"
        )
        output = model(**encodings).last_hidden_state[:, 0]
        normalized = torch.nn.functional.normalize(output, dim=-1)
        for i in range(len(sentences)):
            for j in range(i + 1, len(sentences)):
                print(f"  cos(s{i},{j}) = {float(normalized[i] @ normalized[j]):+.4f}")
        print(f"  CLS 输出 mean={float(output.mean()):+.5f} std={float(output.std()):.5f}")
    del model
    torch.cuda.empty_cache()


def main() -> None:
    xlmr_config = json.loads((MODELS_ROOT / "xlm-roberta-large-facebookai" / "config.json").read_text())
    print(
        "xlmr: arch=%s hidden=%d layers=%d vocab=%d max_pos=%d"
        % (
            xlmr_config["architectures"],
            xlmr_config["hidden_size"],
            xlmr_config["num_hidden_layers"],
            xlmr_config["vocab_size"],
            xlmr_config["max_position_embeddings"],
        )
    )
    probe("xlm-roberta-large", MODELS_ROOT / "xlm-roberta-large-facebookai", SENTENCES)
    probe("bert-base-uncased", MODELS_ROOT / "bert-base-uncased", SENTENCES)


if __name__ == "__main__":
    main()
