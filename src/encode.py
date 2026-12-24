#!/usr/bin/env python
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from config import load_config, load_json, load_model_paths, save_json
from data import ActorRepository, load_actor_repository, load_graphs, validate_dataset
from model import save_pt_bundle, train_or_load_social_features
from runtime import Timer
from utils import JSONTrainLogger, ensure_within_uil, seed_everything, setup_uil_environment


def _require_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求 CUDA，但未检测到可用 GPU。")
    return torch.device(requested)


def _mean_pool_windows(
    sequences: Sequence[Sequence[int]],
    tokenizer: Any,
    encode_fn: Any,
    window_size: int,
    batch_size: int,
    output_dim: int,
    device: torch.device,
) -> torch.Tensor:
    if not sequences:
        return torch.empty((0, output_dim), dtype=torch.float16)
    windows: list[tuple[int, tuple[int, ...]]] = []
    for owner, seq in enumerate(sequences):
        ids = tuple(int(t) for t in seq)
        if not ids:
            windows.append((owner, ()))
            continue
        for start in range(0, len(ids), window_size):
            windows.append((owner, ids[start : start + window_size]))
    feats, owners = [], []
    for start in range(0, len(windows), batch_size):
        chunk = windows[start : start + batch_size]
        batch = tokenizer.pad(
            {"input_ids": [tokenizer.build_inputs_with_special_tokens(list(w)) for _, w in chunk]},
            padding=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        feats.append(encode_fn({k: v.to(device) for k, v in batch.items()}))
        owners.extend(owner for owner, _ in chunk)
    stacked = torch.cat(feats, dim=0).float()
    idx = torch.as_tensor(owners, device=stacked.device, dtype=torch.long)
    pooled = stacked.new_zeros((len(sequences), stacked.shape[-1])).index_add(0, idx, stacked)
    counts = stacked.new_zeros((len(sequences), 1)).index_add(0, idx, stacked.new_ones((stacked.shape[0], 1)))
    return (pooled / counts.clamp_min(1.0)).detach().cpu().to(torch.float16)


def _load_video_frames(video_path: Path, num_frames: int) -> list[Image.Image]:
    if not video_path.is_dir():
        return []
    imgs = [p for p in video_path.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    imgs.sort(key=lambda p: [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", str(p.relative_to(video_path)))])
    frames = []
    for p in imgs:
        try:
            with Image.open(p) as im:
                frames.append(im.convert("RGB"))
        except Exception:
            continue
    if not frames:
        return []
    if len(frames) >= num_frames:
        indices = np.linspace(0, len(frames) - 1, num_frames).round().astype(int).tolist()
    else:
        indices = list(range(len(frames))) + [len(frames) - 1] * (num_frames - len(frames))
    return [frames[i] for i in indices]


def _encode_texts_bundle(actors: ActorRepository, model_paths: Mapping[str, Path], device: torch.device) -> dict[str, dict[str, torch.Tensor]]:
    from transformers import AutoModel, AutoTokenizer, CLIPModel

    bert_tok = AutoTokenizer.from_pretrained(str(model_paths["bert"]), local_files_only=True)
    bert = AutoModel.from_pretrained(str(model_paths["bert"]), local_files_only=True).eval().to(device)
    clip_path = str(model_paths.get("clip", model_paths.get("clip_text_image")))
    clip_tok = AutoTokenizer.from_pretrained(clip_path, local_files_only=True)
    clip = CLIPModel.from_pretrained(clip_path, local_files_only=True).eval().to(device)

    bert_dim = int(bert.config.hidden_size)
    clip_dim = int(clip.config.projection_dim)
    bert_win = 512 - int(bert_tok.num_special_tokens_to_add(pair=False))
    clip_win = int(clip.config.text_config.max_position_embeddings) - int(clip_tok.num_special_tokens_to_add(pair=False))

    bundle: dict[str, dict[str, torch.Tensor]] = {}
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
        for aid in tqdm(actors.ids(), desc="Encoding FP16 text"):
            texts = actors[aid].text_units
            t_feat = _mean_pool_windows(
                [bert_tok.encode(t, add_special_tokens=False, truncation=False) for t in texts],
                bert_tok,
                lambda b: (lambda o: o.pooler_output if getattr(o, "pooler_output", None) is not None else o.last_hidden_state[:, 0])(bert(**b)),
                bert_win, 8, bert_dim, device,
            )
            c_feat = _mean_pool_windows(
                [clip_tok.encode(t, add_special_tokens=False, truncation=False) for t in texts],
                clip_tok,
                lambda b: clip.get_text_features(**b),
                clip_win, 16, clip_dim, device,
            )
            bundle[aid] = {"text": t_feat, "clip_text": c_feat}
    return bundle


def _encode_images_bundle(actors: ActorRepository, model_paths: Mapping[str, Path], device: torch.device) -> dict[str, dict[str, torch.Tensor]]:
    from torchvision.models import ResNet101_Weights, resnet101
    from transformers import CLIPImageProcessor, CLIPModel

    res = resnet101(weights=None)
    res.load_state_dict(torch.load(model_paths["resnet"], map_location="cpu", weights_only=True))
    res.fc = torch.nn.Identity()
    res = res.eval().to(device)
    res_tf = ResNet101_Weights.IMAGENET1K_V2.transforms()

    clip_path = str(model_paths.get("clip", model_paths.get("clip_text_image")))
    clip_proc = CLIPImageProcessor.from_pretrained(clip_path, local_files_only=True)
    clip = CLIPModel.from_pretrained(clip_path, local_files_only=True).eval().to(device)
    clip_dim = int(clip.config.projection_dim)

    bundle: dict[str, dict[str, torch.Tensor]] = {}
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
        for aid in tqdm(actors.ids(), desc="Encoding FP16 images"):
            images: list[Image.Image] = []
            for p in actors[aid].image_paths:
                try:
                    with Image.open(p) as im:
                        images.append(im.convert("RGB"))
                except Exception:
                    continue
            if images:
                i_feat = res(torch.stack([res_tf(im) for im in images]).to(device)).detach().cpu().to(torch.float16)
                c_feat = clip.get_image_features(pixel_values=clip_proc(images=images, return_tensors="pt")["pixel_values"].to(device)).detach().cpu().to(torch.float16)
            else:
                i_feat = torch.empty((0, 2048), dtype=torch.float16)
                c_feat = torch.empty((0, clip_dim), dtype=torch.float16)
            bundle[aid] = {"image": i_feat, "clip_image": c_feat}
    return bundle


def _encode_videos_bundle(actors: ActorRepository, model_paths: Mapping[str, Path], device: torch.device) -> dict[str, dict[str, torch.Tensor]]:
    from transformers import CLIPImageProcessor, CLIPModel, VivitImageProcessor, VivitModel

    vivit_proc = VivitImageProcessor.from_pretrained(str(model_paths["vivit"]), local_files_only=True)
    vivit = VivitModel.from_pretrained(str(model_paths["vivit"]), local_files_only=True).eval().to(device)
    num_frames = int(getattr(vivit.config, "num_frames", 32))
    vivit_dim = int(vivit.config.hidden_size)

    clip_path = str(model_paths.get("clip", model_paths.get("clip_text_video")))
    clip_proc = CLIPImageProcessor.from_pretrained(clip_path, local_files_only=True)
    clip = CLIPModel.from_pretrained(clip_path, local_files_only=True).eval().to(device)
    clip_dim = int(clip.config.projection_dim)

    bundle: dict[str, dict[str, torch.Tensor]] = {}
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
        for aid in tqdm(actors.ids(), desc="Encoding FP16 videos"):
            videos = [frames for vp in actors[aid].video_paths if (frames := _load_video_frames(vp, num_frames))]
            if videos:
                v_list, cv_list = [], []
                for frames in videos:
                    pv = vivit_proc(frames, return_tensors="pt")["pixel_values"].to(device)
                    v_list.append(vivit(pixel_values=pv).last_hidden_state[:, 0])
                    cpv = clip_proc(images=frames, return_tensors="pt")["pixel_values"].to(device)
                    cv_list.append(clip.get_image_features(pixel_values=cpv).float().mean(dim=0, keepdim=True))
                v_feat = torch.cat(v_list, dim=0).detach().cpu().to(torch.float16)
                cv_feat = torch.cat(cv_list, dim=0).detach().cpu().to(torch.float16)
            else:
                v_feat = torch.empty((0, vivit_dim), dtype=torch.float16)
                cv_feat = torch.empty((0, clip_dim), dtype=torch.float16)
            bundle[aid] = {"video": v_feat, "clip_video": cv_feat}
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="只读数据检查与统一 .pt (FP16) 离线特征编码")
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset-root", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config, dataset_root=args.dataset_root)
    setup_uil_environment(config["data"]["dataset_name"])
    seed_everything(int(config["seed"]))

    if args.output_dir:
        out_p = ensure_within_uil(args.output_dir)
        exp_name = config["experiment"]["name"]
        config["paths"]["processed_root"] = str(out_p)
        config["features"]["image_path"] = str(ensure_within_uil(out_p / "common" / "image_features.pt"))
        config["features"]["video_path"] = str(ensure_within_uil(out_p / "common" / "video_features.pt"))
        config["features"]["text_path"] = str(ensure_within_uil(out_p / exp_name / "text_features.pt"))
        config["paths"]["social_path"] = str(ensure_within_uil(out_p / "common" / "social_features.pt"))

    out_root = ensure_within_uil(config["paths"]["output_root"])
    logger = JSONTrainLogger(out_root / "logs" / "train.json", experiment_name=config["experiment"]["name"])

    if args.validate_only:
        with Timer() as t:
            report = validate_dataset(config)
        total_actors = int(report["source_actor_count"]) + int(report["target_actor_count"])
        msg = f"数据检查通过: 演员={total_actors}, 划分={report['split_counts']}, 耗时={t.elapsed():.2f}s"
        print(f"[✓] {msg}")
        logger.log(stage="validate_data", level="INFO", message=msg, duration_seconds=round(t.elapsed(), 2), data=report)
        meta_path = ensure_within_uil(out_root / "results" / "run_metadata.json")
        meta = load_json(meta_path) if meta_path.is_file() else {}
        meta.update({"dataset": config["data"]["dataset_name"], "experiment": config["experiment"]["name"], "seed": config["seed"], "data_validation": report, "status": "validated"})
        save_json(meta, meta_path)
        return

    device = _require_device(args.device)
    actors = load_actor_repository(config)
    model_paths = load_model_paths(config)
    f_cfg = config["features"]

    with Timer() as enc_timer:
        for path_str, fn, label in (
            (f_cfg["image_path"], _encode_images_bundle, "image_features.pt"),
            (f_cfg["video_path"], _encode_videos_bundle, "video_features.pt"),
            (f_cfg["text_path"], _encode_texts_bundle, "text_features.pt"),
        ):
            target = Path(path_str)
            if not args.force and target.is_file():
                print(f"[✓] 已存在，跳过: {target}")
            else:
                save_pt_bundle(target, fn(actors, model_paths, device))
                print(f"[✓] 已保存 {label}: {target}")

        social_target = Path(config["paths"]["social_path"])
        if not args.force and social_target.is_file():
            print(f"[✓] 已存在，跳过: {social_target}")
        else:
            graphs = load_graphs(config, actors)
            train_or_load_social_features(graphs, social_target, config["graph"]["node2vec"], int(config["seed"]), force=args.force)
            print(f"[✓] 已保存 social_features.pt: {social_target}")

    msg = f"全部 .pt 特征准备完成 (耗时={enc_timer.elapsed():.2f}s)"
    print(f"[✓] {msg}")
    logger.log(stage="encode", level="INFO", message=msg, duration_seconds=round(enc_timer.elapsed(), 2), actor_count=len(actors))


if __name__ == "__main__":
    main()
