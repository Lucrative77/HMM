from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from utils.config import load_config, load_model_paths, save_json  # noqa: E402
from models.clip_fusion import CLIPFusionEncoder  # noqa: E402
from models.image_encoder import ImageEncoder  # noqa: E402
from models.mclip_fusion import MCLIPFusionEncoder, MCLIPTextTower  # noqa: E402
from models.text_encoder import TextEncoder  # noqa: E402
from models.video_encoder import VideoEncoder  # noqa: E402


def _parameter_count(module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


def _output_path(value: str, output_root: Path) -> Path:
    target = Path(value).expanduser()
    target = target.resolve() if target.is_absolute() else (PROJECT_ROOT / target).resolve()
    try:
        target.relative_to(output_root)
    except ValueError as exc:
        raise ValueError(f"模型核验报告必须写入当前实验输出目录 {output_root}: {target}") from exc
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="完全离线加载并核验 HMM 正式骨干")
    parser.add_argument("--config", default="configs/douban-imdb/bert&clip.yaml")
    parser.add_argument("--output")
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    config = load_config(args.config)
    model_paths = load_model_paths(config)
    model_config = config["models"]
    mode = str(config["project"]["mode"])
    text_model_key = "xlmr" if mode == "xlmr_mclip" else "bert"
    inventory: dict[str, dict[str, object]] = {}

    text = TextEncoder(
        model_paths[text_model_key]["path"],
        max_length=int(model_config[text_model_key]["max_length"]),
        trainable=False,
    )
    inventory["text"] = {
        "name": model_paths[text_model_key]["identifier"],
        "path": model_paths[text_model_key]["path"],
        "output_dim": text.output_dim,
        "parameters": _parameter_count(text),
    }
    del text
    gc.collect()

    video = VideoEncoder(model_paths["vivit"]["path"], trainable=False)
    inventory["video"] = {
        "name": model_paths["vivit"]["identifier"],
        "path": model_paths["vivit"]["path"],
        "output_dim": video.output_dim,
        "num_frames": video.required_frames,
        "parameters": _parameter_count(video),
    }
    del video
    gc.collect()

    if mode in {"xlmr_mclip", "mbert_mclip"}:
        text_tower = MCLIPTextTower(
            model_paths["mclip"]["path"],
            max_length=int(model_config["mclip"].get("max_length", 128)),
            trainable=False,
        )
        branch = MCLIPFusionEncoder(
            text_tower,
            model_paths["clip_text_image"]["path"],
            trainable=False,
            text_window_stride=int(model_config["mclip"].get("text_window_stride", 96)),
        )
        inventory["mclip"] = {
            "name": model_paths["mclip"]["identifier"],
            "path": model_paths["mclip"]["path"],
            "visual_path": model_paths["clip_text_image"]["path"],
            "output_dim": branch.output_dim,
            "parameters": _parameter_count(branch),
        }
        del branch, text_tower
        gc.collect()
    else:
        for key in ("clip_text_image", "clip_text_video"):
            branch = CLIPFusionEncoder(
                model_paths[key]["path"],
                trainable=False,
            )
            inventory[key] = {
                "name": model_paths[key]["identifier"],
                "path": model_paths[key]["path"],
                "output_dim": branch.output_dim,
                "parameters": _parameter_count(branch),
            }
            del branch
            gc.collect()

    image = ImageEncoder(model_paths["resnet101_weights"]["path"], trainable=False)
    checkpoint = Path(model_paths["resnet101_weights"]["path"])
    inventory["image"] = {
        "name": "resnet101",
        "weights": model_paths["resnet101_weights"]["identifier"],
        "path": str(checkpoint),
        "bytes": checkpoint.stat().st_size,
        "output_dim": image.output_dim,
        "parameters": _parameter_count(image),
    }
    del image
    gc.collect()

    output_root = Path(config["project"]["output_root"]).resolve()
    target = (
        _output_path(args.output, output_root)
        if args.output
        else output_root / "results" / "model_inventory.json"
    )
    payload = {
        "verified_offline": True,
        "models_root": str(Path(config["models"]["root"])),
        "backbones": inventory,
    }
    save_json(payload, target)
    print(json.dumps({"verified_offline": True, "inventory": str(target)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
