from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn.functional as functional
from PIL import Image
from torch import nn

from data.actor_dataset import ActorRecord, load_rgb_image
from data.frame_loader import SampledVideo, deterministic_tuple_indices, tuple_count
from data.graph_loader import PlatformGraph
from features.cache import FeatureCacheStore

from .clip_fusion import CLIPFusionEncoder
from .domain_discriminator import DomainDiscriminator
from .graph_encoder import GraphEncoder
from .image_encoder import ImageEncoder
from .mclip_fusion import MCLIPFusionEncoder, MCLIPTextTower
from .modality_attention import ModalityAttention
from .projection_heads import ProjectionHead, RunningZScore, pad_or_truncate
from .text_encoder import TextEncoder
from .video_encoder import VideoEncoder


@dataclass
class RawSemanticFeatures:
    record: ActorRecord
    images: list[Image.Image]
    videos: list[SampledVideo]
    text: torch.Tensor
    image: torch.Tensor
    video: torch.Tensor
    clip_ti_text: torch.Tensor
    clip_ti_image: torch.Tensor
    clip_tv_text: torch.Tensor
    clip_tv_video: torch.Tensor
    padded_video_frames: int = 0


@dataclass(frozen=True)
class ActorEncodingStats:
    actor_id: str
    text_units: int
    images: int
    videos: int
    full_tuple_count: int
    used_tuple_count: int
    padded_video_frames: int


class HMMSemanticEncoder(nn.Module):
    def __init__(self, config: Mapping[str, Any], model_paths: Mapping[str, Any]) -> None:
        super().__init__()
        self.config = config
        self.feature_cache_enabled = bool(config.get("features", {}).get("enabled", False))
        self.feature_cache: FeatureCacheStore | None = None
        models = config["models"]
        if self.feature_cache_enabled:
            cache_dir = config["features"]["cache_dir"]
            expected_format = str(config["features"].get("format", "hmm_raw_modal_features_v1"))
            self.feature_cache = FeatureCacheStore(cache_dir, expected_format=expected_format)
            metadata = self.feature_cache.read_metadata()
            dimensions = metadata.get("dimensions", {})
            self.text_encoder = None
            self.image_encoder = None
            self.video_encoder = None
            self.clip_text_image = None
            self.clip_text_video = None
            # text 单模态分支消费缓存 features["text"]（由 scripts/reencode_text.py 重编码，
            # 消除 BERT/XLM-R 句向量各向异性塌缩后写入）。CLIP 文本塔特征仅用于
            # 文本—图片/文本—视频跨模态分支。
            text_dim = int(dimensions["text"])
            image_dim = int(dimensions["image"])
            video_dim = int(dimensions["video"])
            clip_ti_dim = int(dimensions["clip_text_image"])
            clip_tv_dim = int(dimensions["clip_text_video"])
        else:
            mode = str(config["project"]["mode"])
            if mode in {"xlmr_mclip", "mbert_mclip"}:
                text_model_key = "xlmr" if mode == "xlmr_mclip" else "bert"
                text_model_config = models[text_model_key]
                text_encoder = TextEncoder(
                    model_paths[text_model_key]["path"],
                    max_length=int(text_model_config["max_length"]),
                    window_stride=int(text_model_config.get("window_stride", 384)),
                    trainable=bool(text_model_config["trainable"]),
                    gradient_checkpointing=bool(
                        text_model_config.get("gradient_checkpointing", False)
                    ),
                    pooling=str(text_model_config.get("pooling", "cls")),
                )
                mclip_tower = MCLIPTextTower(
                    model_paths["mclip"]["path"],
                    model_paths["xlmr_large"]["path"],
                    trainable=bool(models["mclip"]["trainable"]),
                    gradient_checkpointing=bool(models["mclip"].get("gradient_checkpointing", False)),
                )
                clip_text_image = MCLIPFusionEncoder(
                    mclip_tower,
                    models["clip_text_image"]["architecture"],
                    model_paths["clip_text_image"]["path"],
                    trainable=bool(models["clip_text_image"]["trainable"]),
                    gradient_checkpointing=bool(
                        models["clip_text_image"].get("gradient_checkpointing", False)
                    ),
                    text_window_stride=int(models["mclip"].get("text_window_stride", 384)),
                )
                # M-CLIP 文本塔与 ViT-B/32 视觉塔同时服务于文本—图片和文本—视频分支，
                # 共享同一实例以避免重复编码同一批文本。
                clip_text_video = clip_text_image
            else:
                text_encoder = TextEncoder(
                    model_paths["bert"]["path"],
                    max_length=int(models["bert"]["max_length"]),
                    window_stride=int(models["bert"].get("window_stride", 384)),
                    trainable=bool(models["bert"]["trainable"]),
                    gradient_checkpointing=bool(models["bert"].get("gradient_checkpointing", False)),
                )
                clip_text_image = CLIPFusionEncoder(
                    models["clip_text_image"]["architecture"],
                    model_paths["clip_text_image"]["path"],
                    trainable=bool(models["clip_text_image"]["trainable"]),
                    gradient_checkpointing=bool(
                        models["clip_text_image"].get("gradient_checkpointing", False)
                    ),
                    text_window_stride=int(models["clip_text_image"].get("text_window_stride", 64)),
                )
                clip_text_video = CLIPFusionEncoder(
                    models["clip_text_video"]["architecture"],
                    model_paths["clip_text_video"]["path"],
                    trainable=bool(models["clip_text_video"]["trainable"]),
                    gradient_checkpointing=bool(
                        models["clip_text_video"].get("gradient_checkpointing", False)
                    ),
                    text_window_stride=int(models["clip_text_video"].get("text_window_stride", 64)),
                )
            self.text_encoder = text_encoder
            self.image_encoder = ImageEncoder(
                model_paths["resnet101_weights"]["path"],
                trainable=bool(models["resnet"]["trainable"]),
            )
            self.video_encoder = VideoEncoder(
                model_paths["vivit"]["path"],
                trainable=bool(models["vivit"]["trainable"]),
                gradient_checkpointing=bool(models["vivit"].get("gradient_checkpointing", False)),
                pooling=str(models["vivit"].get("pooling", "cls")),
            )
            self.clip_text_image = clip_text_image
            self.clip_text_video = clip_text_video
            text_dim = self.text_encoder.output_dim
            image_dim = self.image_encoder.output_dim
            video_dim = self.video_encoder.output_dim
            clip_ti_dim = self.clip_text_image.output_dim
            clip_tv_dim = self.clip_text_video.output_dim
        self.clip_text_image_dim = clip_ti_dim
        self.clip_text_video_dim = clip_tv_dim
        fusion_dim = int(config["model"]["fusion_dim"])
        hidden_dim = int(config["model"]["projection_hidden_dim"])
        dropout = float(config["model"]["projection_dropout"])
        self.fusion_dim = fusion_dim
        self.text_projection = ProjectionHead(text_dim, hidden_dim, fusion_dim, dropout)
        self.image_projection = ProjectionHead(image_dim, hidden_dim, fusion_dim, dropout)
        self.video_projection = ProjectionHead(video_dim, hidden_dim, fusion_dim, dropout)
        self.text_image_projection = ProjectionHead(
            2 * clip_ti_dim, hidden_dim, fusion_dim, dropout
        )
        self.text_video_projection = ProjectionHead(
            2 * clip_tv_dim, hidden_dim, fusion_dim, dropout
        )
        eps = float(config["model"].get("similarity_eps", 1.0e-6))
        self.text_image_zscore = RunningZScore(eps)
        self.text_video_zscore = RunningZScore(eps)
        self.modality_attention = ModalityAttention(5)
        self.preprocessing = dict(config["preprocessing"])
        self.encoder_batch_size = dict(config["model"]["encoder_batch_size"])
        self.seed = int(config["seed"])

    def _encode_raw(self, record: ActorRecord) -> RawSemanticFeatures:
        if self.feature_cache_enabled:
            if self.feature_cache is None:
                raise RuntimeError("feature_cache_enabled=True 但缓存存储未初始化")
            device = next(self.parameters()).device
            cached = self.feature_cache.read_actor(record, device)
            features = cached["features"]
            return RawSemanticFeatures(
                record=record,
                images=[],
                videos=[],
                text=features["text"],
                image=features["image"],
                video=features["video"],
                clip_ti_text=features["clip_ti_text"],
                clip_ti_image=features["clip_ti_image"],
                clip_tv_text=features["clip_tv_text"],
                clip_tv_video=features["clip_tv_video"],
                padded_video_frames=int(cached.get("padded_video_frames", 0)),
            )
        if self.text_encoder is None or self.image_encoder is None or self.video_encoder is None:
            raise RuntimeError("非缓存模式缺少单模态编码器")
        if self.clip_text_image is None or self.clip_text_video is None:
            raise RuntimeError("非缓存模式缺少 CLIP 编码器")
        texts = list(record.text_units)
        images = [image for path in record.image_paths if (image := load_rgb_image(path)) is not None]
        videos = self.video_encoder.load_videos(
            list(record.video_paths), str(self.preprocessing.get("video_padding", "last"))
        )
        padded_video_frames = sum(video.padded_frame_count for video in videos)
        clip_ti_text = self.clip_text_image.encode_texts(texts, int(self.encoder_batch_size["text"]))
        # M-CLIP 模式下文本—图片与文本—视频分支共享同一文本塔，避免重复编码。
        clip_tv_text = (
            clip_ti_text
            if self.clip_text_video is self.clip_text_image
            else self.clip_text_video.encode_texts(texts, int(self.encoder_batch_size["text"]))
        )
        return RawSemanticFeatures(
            record=record,
            images=images,
            videos=videos,
            text=self.text_encoder(texts, int(self.encoder_batch_size["text"])),
            image=self.image_encoder(images, int(self.encoder_batch_size["image"])),
            video=self.video_encoder(videos, int(self.encoder_batch_size["video"])),
            clip_ti_text=clip_ti_text,
            clip_ti_image=self.clip_text_image.encode_images(images, int(self.encoder_batch_size["image"])),
            clip_tv_text=clip_tv_text,
            clip_tv_video=self.clip_text_video.encode_videos(
                videos, int(self.encoder_batch_size["clip_frame"])
            ),
            padded_video_frames=padded_video_frames,
        )

    @staticmethod
    def _pairwise_cosine(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        if left.numel() == 0 or right.numel() == 0:
            return left.new_empty((left.shape[0], right.shape[0]))
        normalized_left = functional.normalize(left, dim=-1)
        normalized_right = functional.normalize(right, dim=-1)
        return normalized_left @ normalized_right.transpose(0, 1)

    def _normalize_batch_similarities(
        self, raw_features: Sequence[RawSemanticFeatures]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        ti_values = [self._pairwise_cosine(raw.clip_ti_text, raw.clip_ti_image) for raw in raw_features]
        tv_values = [self._pairwise_cosine(raw.clip_tv_text, raw.clip_tv_video) for raw in raw_features]

        def normalize(chunks: list[torch.Tensor], normalizer: RunningZScore) -> list[torch.Tensor]:
            sizes = [chunk.numel() for chunk in chunks]
            nonempty = [chunk.reshape(-1) for chunk in chunks if chunk.numel()]
            if not nonempty:
                return chunks
            merged = torch.cat(nonempty)
            normalized = normalizer(merged, torch.ones_like(merged, dtype=torch.bool))
            outputs: list[torch.Tensor] = []
            offset = 0
            for chunk, size in zip(chunks, sizes, strict=True):
                if size == 0:
                    outputs.append(chunk)
                else:
                    outputs.append(normalized[offset : offset + size].view_as(chunk))
                    offset += size
            return outputs

        return normalize(ti_values, self.text_image_zscore), normalize(tv_values, self.text_video_zscore)

    def _project_actor(
        self,
        raw: RawSemanticFeatures,
        normalized_ti: torch.Tensor,
        normalized_tv: torch.Tensor,
    ) -> tuple[torch.Tensor, ActorEncodingStats]:
        device = next(self.parameters()).device
        text_valid = raw.text.shape[0] > 0
        image_valid = raw.image.shape[0] > 0
        video_valid = raw.video.shape[0] > 0
        text_size = max(1, raw.text.shape[0])
        image_size = max(1, raw.image.shape[0])
        video_size = max(1, raw.video.shape[0])

        text_projected = (
            pad_or_truncate(self.text_projection(raw.text), self.fusion_dim)
            if text_valid
            else torch.zeros((1, self.fusion_dim), device=device)
        )
        image_projected = (
            pad_or_truncate(self.image_projection(raw.image), self.fusion_dim)
            if image_valid
            else torch.zeros((1, self.fusion_dim), device=device)
        )
        video_projected = (
            pad_or_truncate(self.video_projection(raw.video), self.fusion_dim)
            if video_valid
            else torch.zeros((1, self.fusion_dim), device=device)
        )

        if text_valid and image_valid:
            ti_text = raw.clip_ti_text[:, None, :].expand(-1, raw.clip_ti_image.shape[0], -1)
            ti_image = raw.clip_ti_image[None, :, :].expand(raw.clip_ti_text.shape[0], -1, -1)
            ti_concat = torch.cat((ti_text, ti_image), dim=-1).reshape(-1, 2 * self.clip_text_image_dim)
            ti_projected = self.text_image_projection(ti_concat).view(text_size, image_size, self.fusion_dim)
            ti_projected = ti_projected * torch.sigmoid(normalized_ti).unsqueeze(-1)
        else:
            ti_projected = torch.zeros((text_size, image_size, self.fusion_dim), device=device)

        if text_valid and video_valid:
            tv_text = raw.clip_tv_text[:, None, :].expand(-1, raw.clip_tv_video.shape[0], -1)
            tv_video = raw.clip_tv_video[None, :, :].expand(raw.clip_tv_text.shape[0], -1, -1)
            tv_concat = torch.cat((tv_text, tv_video), dim=-1).reshape(-1, 2 * self.clip_text_video_dim)
            tv_projected = self.text_video_projection(tv_concat).view(text_size, video_size, self.fusion_dim)
            tv_projected = tv_projected * torch.sigmoid(normalized_tv).unsqueeze(-1)
        else:
            tv_projected = torch.zeros((text_size, video_size, self.fusion_dim), device=device)

        full_count = tuple_count(raw.text.shape[0], raw.image.shape[0], raw.video.shape[0])
        grid = torch.cartesian_prod(
            torch.arange(text_size, device=device),
            torch.arange(image_size, device=device),
            torch.arange(video_size, device=device),
        )
        if grid.ndim == 1:
            grid = grid.unsqueeze(0)
        selected = deterministic_tuple_indices(
            full_count,
            self.preprocessing.get("max_tuples_per_user"),
            self.seed,
            raw.record.actor_id,
        )
        if len(selected) != full_count:
            grid = grid[torch.tensor(selected, device=device, dtype=torch.long)]
        text_indices, image_indices, video_indices = grid.unbind(dim=1)
        modal_features = torch.stack(
            (
                text_projected[text_indices],
                image_projected[image_indices],
                video_projected[video_indices],
                ti_projected[text_indices, image_indices],
                tv_projected[text_indices, video_indices],
            ),
            dim=1,
        )
        mask_row = torch.tensor(
            [
                text_valid,
                image_valid,
                video_valid,
                text_valid and image_valid,
                text_valid and video_valid,
            ],
            device=device,
            dtype=torch.bool,
        )
        modality_mask = mask_row.unsqueeze(0).expand(modal_features.shape[0], -1)
        tuple_embeddings, _ = self.modality_attention(modal_features, modality_mask)
        semantic = tuple_embeddings.mean(dim=0)
        stats = ActorEncodingStats(
            actor_id=raw.record.actor_id,
            text_units=raw.text.shape[0],
            images=raw.image.shape[0],
            videos=raw.video.shape[0],
            full_tuple_count=full_count,
            used_tuple_count=tuple_embeddings.shape[0],
            padded_video_frames=raw.padded_video_frames,
        )
        return semantic, stats

    def forward(self, records: Sequence[ActorRecord]) -> tuple[torch.Tensor, list[ActorEncodingStats]]:
        raw = [self._encode_raw(record) for record in records]
        normalized_ti, normalized_tv = self._normalize_batch_similarities(raw)
        outputs: list[torch.Tensor] = []
        stats: list[ActorEncodingStats] = []
        for features, ti_similarity, tv_similarity in zip(raw, normalized_ti, normalized_tv, strict=True):
            output, actor_stats = self._project_actor(features, ti_similarity, tv_similarity)
            outputs.append(output)
            stats.append(actor_stats)
        return torch.stack(outputs), stats


class HMMModel(nn.Module):
    def __init__(
        self,
        config: Mapping[str, Any],
        model_paths: Mapping[str, Any],
        graphs: Mapping[str, PlatformGraph],
    ) -> None:
        super().__init__()
        self.config = config
        self.semantic_encoder = HMMSemanticEncoder(config, model_paths)
        node2vec_root = Path(config["paths"]["node2vec_dir"])
        node2vec_paths = {platform: node2vec_root / f"{platform}.npz" for platform in graphs}
        self.graph_encoder = GraphEncoder(
            graphs=graphs,
            node2vec_paths=node2vec_paths,
            input_dim=int(config["graph"]["node2vec"]["dimensions"]),
            output_dim=int(config["model"]["fusion_dim"]),
            fixed_embeddings=bool(config["graph"]["node2vec"].get("fixed", True)),
            negative_slope=float(config["model"]["gat"]["negative_slope"]),
        )
        self.domain_discriminator = DomainDiscriminator(
            int(config["model"]["fusion_dim"]),
            float(config["model"]["discriminator_dropout"]),
        )

    def encode_users(
        self, records: Sequence[ActorRecord]
    ) -> tuple[torch.Tensor, list[ActorEncodingStats], list[torch.Tensor]]:
        semantics, stats = self.semantic_encoder(records)
        actor_ids = [record.actor_id for record in records]
        platforms = [record.platform for record in records]
        final, graph_attention = self.graph_encoder.forward_batch(actor_ids, platforms, semantics)
        return final, stats, graph_attention

    @staticmethod
    def score(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        # 余弦评分：L2 归一化后内积。
        # 避免 BPR 通过放大向量范数“作弊”满足训练集排序（范数膨胀），
        # 使训练/评估的打分口径一致且评分尺度有界。
        return (functional.normalize(left, dim=-1) * functional.normalize(right, dim=-1)).sum(dim=-1)

    def discriminate(self, embeddings: torch.Tensor, coefficient: float) -> torch.Tensor:
        return self.domain_discriminator(embeddings, coefficient)

    def parameter_groups(self, encoder_learning_rate: float, learning_rate: float) -> list[dict[str, Any]]:
        encoder_modules = tuple(
            module
            for module in (
                self.semantic_encoder.text_encoder,
                self.semantic_encoder.image_encoder,
                self.semantic_encoder.video_encoder,
                self.semantic_encoder.clip_text_image,
                self.semantic_encoder.clip_text_video,
            )
            if module is not None
        )
        encoder_parameters = [
            parameter
            for parameter in chain.from_iterable(module.parameters() for module in encoder_modules)
            if parameter.requires_grad
        ]
        encoder_ids = {id(parameter) for parameter in encoder_parameters}
        new_parameters = [
            parameter for parameter in self.parameters() if parameter.requires_grad and id(parameter) not in encoder_ids
        ]
        groups: list[dict[str, Any]] = []
        if encoder_parameters:
            groups.append({"params": encoder_parameters, "lr": float(encoder_learning_rate)})
        groups.append({"params": new_parameters, "lr": float(learning_rate)})
        return groups

    def freeze_report(self) -> dict[str, bool | str]:
        if self.semantic_encoder.feature_cache_enabled:
            return {
                "feature_cache_enabled": True,
                "encoder_training": "offline_preencoded",
                "bert_trainable": False,
                "resnet101_trainable": False,
                "vivit_trainable": False,
                "clip_rn101_trainable": False,
                "clip_vit_b32_trainable": False,
            }
        mode = str(self.config["project"]["mode"])
        if mode in {"xlmr_mclip", "mbert_mclip"}:
            text_key = "xlmr_trainable" if mode == "xlmr_mclip" else "bert_trainable"
            return {
                "feature_cache_enabled": False,
                text_key: bool(self.semantic_encoder.text_encoder.trainable),
                "resnet101_trainable": bool(self.semantic_encoder.image_encoder.trainable),
                "vivit_trainable": bool(self.semantic_encoder.video_encoder.trainable),
                "mclip_text_trainable": bool(
                    self.semantic_encoder.clip_text_image.text_tower.trainable
                ),
                "clip_vit_b32_trainable": bool(self.semantic_encoder.clip_text_image.trainable),
            }
        return {
            "feature_cache_enabled": False,
            "bert_trainable": bool(self.semantic_encoder.text_encoder.trainable),
            "resnet101_trainable": bool(self.semantic_encoder.image_encoder.trainable),
            "vivit_trainable": bool(self.semantic_encoder.video_encoder.trainable),
            "clip_rn101_trainable": bool(self.semantic_encoder.clip_text_image.trainable),
            "clip_vit_b32_trainable": bool(self.semantic_encoder.clip_text_video.trainable),
        }
