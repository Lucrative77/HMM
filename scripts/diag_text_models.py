#!/usr/bin/env python
"""对比诊断 XLM-R / BERT 系列文本模型：CLS vs mean pooling 的判别力 + 权重健康检查。

在 GPU 节点运行（登录节点会 OOM）：
    python scripts/diag_text_models.py

对每个候选模型打印：
  1. 分词统计（token 数、UNK 数）；
  2. 6 条差异明显的句子（中英、主题完全不同）两两余弦，分别用 CLS 与 mean pooling；
  3. 权重健康检查：embedding 与最后层的 norm、NaN/Inf 计数、是否重复张量。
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


def check_weights(model: torch.nn.Module, label: str) -> None:
    print(f"  --- 权重健康检查 ({label}) ---")
    tensors = [param.detach() for param in model.parameters()]
    if not tensors:
        print("  (无参数)")
        return
    flat = torch.cat([t.reshape(-1) for t in tensors])
    nan_count = int(torch.isnan(flat).sum())
    inf_count = int(torch.isinf(flat).sum())
    zero_count = int((flat == 0).sum())
    embedding_norm = float(tensors[0].norm())
    last_norm = float(tensors[-1].norm())
    print(
        f"  params={flat.numel():,} NaN={nan_count} Inf={inf_count} zeros={zero_count} "
        f"| emb_norm={embedding_norm:.3f} last_norm={last_norm:.3f}"
    )
    # 检查是否有大量完全相同的层（权重被复制填充）
    names = [n for n, _ in model.named_parameters()]
    if len(names) >= 4:
        sample_a = dict(model.named_parameters())[names[len(names) // 2]].detach()
        sample_b = dict(model.named_parameters())[names[-1]].detach()
        if sample_a.shape == sample_b.shape:
            diff = float((sample_a - sample_b).abs().mean())
            print(f"  中间层 vs 最后层 权重平均绝对差 = {diff:.6f} (接近0说明层间权重重复)")
        else:
            print(f"  中间层 shape={tuple(sample_a.shape)} 最后层 shape={tuple(sample_b.shape)}")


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
        output = model(**encodings).last_hidden_state
        cls_vec = torch.nn.functional.normalize(output[:, 0], dim=-1)
        attention_mask = encodings["attention_mask"].unsqueeze(-1).float()
        mean_vec = torch.nn.functional.normalize((output * attention_mask).sum(1) / attention_mask.sum(1), dim=-1)
        for name, vec in (("CLS", cls_vec), ("mean", mean_vec)):
            cos_vals = []
            for i in range(len(sentences)):
                for j in range(i + 1, len(sentences)):
                    cos_vals.append(float(vec[i] @ vec[j]))
            print(f"  [{name:>4}] 余弦 min={min(cos_vals):+.4f} max={max(cos_vals):+.4f}")
            for i, j in ((0, 1), (2, 3), (0, 2), (4, 5)):
                print(f"           cos(s{i},{j}) = {float(vec[i] @ vec[j]):+.4f}")
        check_weights(model, label)
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    candidates = [
        ("xlm-roberta-large(facebookai)", MODELS_ROOT / "FacebookAI-xlm-roberta-large"),
        ("xlm-roberta-base", MODELS_ROOT / "FacebookAI-xlm-roberta-base"),
        ("bert-base-multilingual-cased", MODELS_ROOT / "bert-base-multilingual-cased"),
        ("bert-base-chinese", MODELS_ROOT / "bert-base-chinese"),
    ]
    for label, path in candidates:
        probe(label, path, SENTENCES)
    print("完成")


if __name__ == "__main__":
    main()
