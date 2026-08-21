from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_yaml(relative: str) -> dict:
    with (PROJECT_ROOT / relative).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def test_crosslingual_adapted_config_structure() -> None:
    config = load_yaml("configs/hmm_crosslingual_adapted.yaml")

    assert config["project"]["mode"] == "crosslingual_adapted"
    assert config["project"]["model_label"] == "HMM-CrossLingual-Adapted"
    assert config["features"]["cache_dir"] == "outputs/feature_cache/hmm_crosslingual_adapted"
    assert config["features"]["format"] == "hmm_raw_modal_features_v2_xlmr_mclip"

    models = config["models"]
    assert "xlmr" in models
    assert "mclip" in models
    assert models["xlmr"]["identifier"] == "FacebookAI/xlm-roberta-base"
    assert models["xlmr"]["pooling"] == "cls"
    assert models["mclip"]["identifier"] == "M-CLIP/XLM-Roberta-Large-Vit-B-32"
    assert models["clip_text_image"]["architecture"] == "ViT-B-32"
    assert models["clip_text_video"]["architecture"] == "ViT-B-32"
    assert models["manifest_path"] == "hmm_crosslingual/model_manifest.json"


def test_strict_config_keeps_bert_clip() -> None:
    config = load_yaml("configs/hmm_strict.yaml")

    assert config["project"]["mode"] == "strict"
    assert config["project"]["model_label"] == "HMM"
    models = config["models"]
    assert models["bert"]["identifier"] == "bert-base-uncased"
    assert models["clip_text_image"]["architecture"] == "RN101"
    assert models["clip_text_video"]["architecture"] == "ViT-B-32"
    assert config["preprocessing"]["max_tuples_per_user"] is None