from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from data import ActorRecord, PlatformGraph
from utils import ensure_within_uil


class SafeBatchNorm1d(nn.BatchNorm1d):
    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if self.training and value.ndim == 2 and value.shape[0] <= 1:
            return F.batch_norm(
                value, self.running_mean, self.running_var, self.weight, self.bias, False, self.momentum, self.eps
            )
        return super().forward(value)


class ProjectionHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            SafeBatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            SafeBatchNorm1d(output_dim),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.network(value)


class RunningZScore(nn.Module):
    def __init__(self, eps: float = 1.0e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.register_buffer("running_count", torch.tensor(0.0, dtype=torch.float64))
        self.register_buffer("running_mean", torch.tensor(0.0, dtype=torch.float64))
        self.register_buffer("running_m2", torch.tensor(0.0, dtype=torch.float64))

    @torch.no_grad()
    def _update(self, valid: torch.Tensor) -> None:
        values = valid.detach().double()
        count = float(values.numel())
        if count == 0:
            return
        mean = values.mean().to(self.running_mean.device)
        m2 = ((values - mean.to(values.device)) ** 2).sum().to(self.running_m2.device)
        if self.running_count.item() == 0:
            self.running_count.fill_(count)
            self.running_mean.copy_(mean)
            self.running_m2.copy_(m2)
            return
        delta = mean - self.running_mean
        total = self.running_count + count
        self.running_mean.add_(delta * count / total)
        self.running_m2.add_(m2 + delta.square() * self.running_count * count / total)
        self.running_count.copy_(total)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if values.numel() == 0:
            return values
        if self.training:
            mean = values.mean()
            std = values.std(unbiased=False)
            self._update(values)
        else:
            if self.running_count.item() <= 0:
                return torch.zeros_like(values)
            mean = self.running_mean.to(dtype=values.dtype, device=values.device)
            std = (self.running_m2 / self.running_count.clamp_min(1.0)).sqrt().to(dtype=values.dtype, device=values.device)
        return (values - mean) / (std + self.eps)


class ModalityAttention(nn.Module):
    def __init__(self, modality_count: int = 5) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(modality_count, modality_count),
            nn.GELU(),
            nn.Linear(modality_count, modality_count),
            nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor, modality_mask: torch.Tensor) -> torch.Tensor:
        weights = self.network(features.mean(dim=-1)) * modality_mask.to(features.dtype)
        return (weights.unsqueeze(-1) * features).sum(dim=1)


class LocalGraphAttention(nn.Module):
    def __init__(self, dimension: int, negative_slope: float = 0.2) -> None:
        super().__init__()
        self.attention = nn.Parameter(torch.empty(2 * dimension))
        self.activation = nn.LeakyReLU(negative_slope)
        nn.init.xavier_uniform_(self.attention.view(1, -1))

    def forward(self, center: torch.Tensor, neighbors: torch.Tensor) -> torch.Tensor:
        if neighbors.numel() == 0:
            return center
        candidates = torch.cat((center.unsqueeze(0), neighbors), dim=0)
        repeated_center = center.unsqueeze(0).expand(candidates.shape[0], -1)
        logits = self.activation(torch.cat((repeated_center, candidates), dim=-1) @ self.attention)
        weights = torch.softmax(logits, dim=0)
        return (weights.unsqueeze(-1) * candidates).sum(dim=0)


class GraphEncoder(nn.Module):
    """按平台独立维护结构特征投影与局部图注意力 (GAT) 的图编码器。"""

    def __init__(
        self,
        graphs: Mapping[str, PlatformGraph],
        social_path: str | Path,
        input_dim: int,
        output_dim: int,
        fixed_embeddings: bool = True,
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        self.graphs = dict(graphs)
        platforms = sorted(graphs)
        path = Path(social_path)
        if not path.is_file():
            raise FileNotFoundError(f"社交结构特征文件不存在: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=False)

        node_ids: list[str] = []
        vectors: list[torch.Tensor] = []
        for platform in platforms:
            if platform not in payload:
                raise KeyError(f"{path} 缺少平台 {platform} 的社交特征")
            p_data = payload[platform]
            p_vecs = p_data["vectors"].float()
            by_id = {str(nid): p_vecs[i] for i, nid in enumerate(p_data["node_ids"])}
            for nid in graphs[platform].node_ids:
                node_ids.append(nid)
                vectors.append(by_id.get(nid, torch.zeros(input_dim, dtype=torch.float32)))

        self.node_index = {nid: idx for idx, nid in enumerate(node_ids)}
        tensor = torch.stack(vectors)
        if fixed_embeddings:
            self.register_buffer("node2vec", tensor)
        else:
            self.node2vec = nn.Parameter(tensor)

        self.structure_projections = nn.ModuleDict({
            p: nn.Sequential(nn.Linear(input_dim, output_dim), nn.LeakyReLU(negative_slope)) for p in platforms
        })
        self.local_attentions = nn.ModuleDict({
            p: LocalGraphAttention(output_dim, negative_slope) for p in platforms
        })

    def _structural(self, platform: str, node_ids: Sequence[str]) -> torch.Tensor:
        indices = torch.tensor([self.node_index[nid] for nid in node_ids], device=self.node2vec.device)
        return self.structure_projections[platform](self.node2vec[indices])

    def forward_batch(self, actor_ids: Sequence[str], platforms: Sequence[str], semantics: torch.Tensor) -> torch.Tensor:
        outputs: list[torch.Tensor] = []
        for aid, platform, semantic in zip(actor_ids, platforms, semantics, strict=True):
            center = semantic + self._structural(platform, [aid])[0]
            neighbors = self.graphs[platform].adjacency.get(aid, ())
            if neighbors:
                center = self.local_attentions[platform](center, self._structural(platform, neighbors))
            outputs.append(center)
        return torch.stack(outputs)


class DomainDiscriminator(nn.Module):
    def __init__(self, dimension: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(dimension, dimension),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            nn.Linear(dimension, 2),
        )

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.network(embeddings)


def save_pt_bundle(path: str | Path, data: Mapping[str, Any]) -> Path:
    """以原子替换方式保存单个 .pt 特征文件，写入路径必须在 UIL 内。"""
    target = ensure_within_uil(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ensure_within_uil(target.with_suffix(".pt.tmp"))
    torch.save(dict(data), tmp_path)
    tmp_path.replace(target)
    return target


class FeatureBundleStore:
    """统一加载 common/{image,video}_features.pt 与 <exp>/text_features.pt（固定 FP16 存盘）。"""

    def __init__(self, text_path: str | Path, image_path: str | Path, video_path: str | Path, preload: bool = True) -> None:
        self.text_path = ensure_within_uil(text_path)
        self.image_path = ensure_within_uil(image_path)
        self.video_path = ensure_within_uil(video_path)
        self._text: dict[str, dict[str, torch.Tensor]] = {}
        self._image: dict[str, dict[str, torch.Tensor]] = {}
        self._video: dict[str, dict[str, torch.Tensor]] = {}
        if preload:
            self.load()

    def load(self) -> None:
        for attr, path, label in (
            ("_text", self.text_path, "文本特征"),
            ("_image", self.image_path, "图片特征"),
            ("_video", self.video_path, "视频特征"),
        ):
            if not path.is_file():
                raise FileNotFoundError(f"缺少 {label} 文件: {path}")
            setattr(self, attr, torch.load(path, map_location="cpu", weights_only=False))

    def infer_dimensions(self) -> dict[str, int]:
        dims = {"text": 768, "clip_text": 512, "image": 2048, "clip_image": 512, "video": 768, "clip_video": 512}
        for bundle, keys in (
            (self._text, ("text", "clip_text")),
            (self._image, ("image", "clip_image")),
            (self._video, ("video", "clip_video")),
        ):
            first = next(iter(bundle.values()), None) if bundle else None
            if first:
                for k in keys:
                    if k in first:
                        dims[k] = int(first[k].shape[-1])
        return dims

    def get_actor(self, actor_id: str, device: torch.device) -> dict[str, torch.Tensor]:
        t = self._text[actor_id]
        i = self._image[actor_id]
        v = self._video[actor_id]
        return {
            "text": t["text"].to(device=device, dtype=torch.float32),
            "clip_text": t["clip_text"].to(device=device, dtype=torch.float32),
            "image": i["image"].to(device=device, dtype=torch.float32),
            "clip_image": i["clip_image"].to(device=device, dtype=torch.float32),
            "video": v["video"].to(device=device, dtype=torch.float32),
            "clip_video": v["clip_video"].to(device=device, dtype=torch.float32),
        }


class PlatformSemanticEncoder(nn.Module):
    """单平台独立的特征投影、跨模态相似度归一化与多模态注意力融合分支。"""

    def __init__(
        self,
        text_dim: int,
        image_dim: int,
        video_dim: int,
        clip_ti_dim: int,
        clip_tv_dim: int,
        fusion_dim: int,
        hidden_dim: int,
        dropout: float,
        similarity_eps: float,
    ) -> None:
        super().__init__()
        self.fusion_dim = fusion_dim
        self.clip_ti_dim = clip_ti_dim
        self.clip_tv_dim = clip_tv_dim

        self.text_projection = ProjectionHead(text_dim, hidden_dim, fusion_dim, dropout)
        self.image_projection = ProjectionHead(image_dim, hidden_dim, fusion_dim, dropout)
        self.video_projection = ProjectionHead(video_dim, hidden_dim, fusion_dim, dropout)
        self.text_image_projection = ProjectionHead(2 * clip_ti_dim, hidden_dim, fusion_dim, dropout)
        self.text_video_projection = ProjectionHead(2 * clip_tv_dim, hidden_dim, fusion_dim, dropout)
        self.text_image_zscore = RunningZScore(similarity_eps)
        self.text_video_zscore = RunningZScore(similarity_eps)
        self.modality_attention = ModalityAttention(5)

    @staticmethod
    def _pairwise_cosine(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        if left.numel() == 0 or right.numel() == 0:
            return left.new_empty((left.shape[0], right.shape[0]))
        return F.normalize(left, dim=-1) @ F.normalize(right, dim=-1).transpose(0, 1)

    def normalize_similarities(self, raw_list: Sequence[dict[str, torch.Tensor]]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        def _norm(chunks: list[torch.Tensor], normalizer: RunningZScore) -> list[torch.Tensor]:
            nonempty = [c.reshape(-1) for c in chunks if c.numel()]
            if not nonempty:
                return chunks
            normalized = normalizer(torch.cat(nonempty))
            outputs, offset = [], 0
            for chunk in chunks:
                size = chunk.numel()
                outputs.append(normalized[offset : offset + size].view_as(chunk) if size else chunk)
                offset += size
            return outputs

        ti_list = [self._pairwise_cosine(r["clip_text"], r["clip_image"]) for r in raw_list]
        tv_list = [self._pairwise_cosine(r["clip_text"], r["clip_video"]) for r in raw_list]
        return _norm(ti_list, self.text_image_zscore), _norm(tv_list, self.text_video_zscore)

    def project_actor(self, raw: dict[str, torch.Tensor], norm_ti: torch.Tensor, norm_tv: torch.Tensor) -> torch.Tensor:
        device = next(self.parameters()).device
        t_feat, i_feat, v_feat = raw["text"], raw["image"], raw["video"]
        t_valid, i_valid, v_valid = t_feat.shape[0] > 0, i_feat.shape[0] > 0, v_feat.shape[0] > 0
        t_size, i_size, v_size = max(1, t_feat.shape[0]), max(1, i_feat.shape[0]), max(1, v_feat.shape[0])

        p_text = self.text_projection(t_feat) if t_valid else torch.zeros((1, self.fusion_dim), device=device)
        p_image = self.image_projection(i_feat) if i_valid else torch.zeros((1, self.fusion_dim), device=device)
        p_video = self.video_projection(v_feat) if v_valid else torch.zeros((1, self.fusion_dim), device=device)

        if t_valid and i_valid:
            c_ti = torch.cat((
                raw["clip_text"][:, None, :].expand(-1, i_size, -1),
                raw["clip_image"][None, :, :].expand(t_size, -1, -1),
            ), dim=-1).reshape(-1, 2 * self.clip_ti_dim)
            p_ti = self.text_image_projection(c_ti).view(t_size, i_size, self.fusion_dim) * torch.sigmoid(norm_ti).unsqueeze(-1)
        else:
            p_ti = torch.zeros((t_size, i_size, self.fusion_dim), device=device)

        if t_valid and v_valid:
            c_tv = torch.cat((
                raw["clip_text"][:, None, :].expand(-1, v_size, -1),
                raw["clip_video"][None, :, :].expand(t_size, -1, -1),
            ), dim=-1).reshape(-1, 2 * self.clip_tv_dim)
            p_tv = self.text_video_projection(c_tv).view(t_size, v_size, self.fusion_dim) * torch.sigmoid(norm_tv).unsqueeze(-1)
        else:
            p_tv = torch.zeros((t_size, v_size, self.fusion_dim), device=device)

        grid = torch.cartesian_prod(
            torch.arange(t_size, device=device),
            torch.arange(i_size, device=device),
            torch.arange(v_size, device=device),
        )
        if grid.ndim == 1:
            grid = grid.unsqueeze(0)
        t_idx, i_idx, v_idx = grid.unbind(dim=1)
        modals = torch.stack((p_text[t_idx], p_image[i_idx], p_video[v_idx], p_ti[t_idx, i_idx], p_tv[t_idx, v_idx]), dim=1)
        mask = torch.tensor(
            [t_valid, i_valid, v_valid, t_valid and i_valid, t_valid and v_valid], device=device, dtype=torch.bool
        ).unsqueeze(0).expand(modals.shape[0], -1)
        return self.modality_attention(modals, mask).mean(dim=0)


class HMMSemanticEncoder(nn.Module):
    """按平台独立编码语义模态与多模态注意力融合模块。"""

    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__()
        f_cfg = config["features"]
        self.bundle_store = FeatureBundleStore(f_cfg["text_path"], f_cfg["image_path"], f_cfg["video_path"], preload=True)
        dims = self.bundle_store.infer_dimensions()
        model_cfg = config["model"]
        self.fusion_dim = int(model_cfg["fusion_dim"])
        platforms = tuple(dict.fromkeys((str(config["data"]["source_platform"]), str(config["data"]["target_platform"]))))
        self.platform_encoders = nn.ModuleDict({
            p: PlatformSemanticEncoder(
                text_dim=dims["text"],
                image_dim=dims["image"],
                video_dim=dims["video"],
                clip_ti_dim=dims["clip_text"],
                clip_tv_dim=dims["clip_text"],
                fusion_dim=self.fusion_dim,
                hidden_dim=int(model_cfg["projection_hidden_dim"]),
                dropout=float(model_cfg["projection_dropout"]),
                similarity_eps=float(model_cfg.get("similarity_eps", 1.0e-6)),
            )
            for p in platforms
        })

    def forward(self, records: Sequence[ActorRecord]) -> torch.Tensor:
        device = next(self.parameters()).device
        if not records:
            return torch.empty((0, self.fusion_dim), device=device)

        raw_list = [self.bundle_store.get_actor(r.actor_id, device) for r in records]
        by_platform: dict[str, list[int]] = {}
        for idx, r in enumerate(records):
            by_platform.setdefault(r.platform, []).append(idx)

        semantics: list[torch.Tensor | None] = [None] * len(records)
        for platform, indices in by_platform.items():
            branch = self.platform_encoders[platform]
            p_raws = [raw_list[i] for i in indices]
            norm_ti, norm_tv = branch.normalize_similarities(p_raws)
            for idx, raw, ti, tv in zip(indices, p_raws, norm_ti, norm_tv, strict=True):
                semantics[idx] = branch.project_actor(raw, ti, tv)
        return torch.stack([item for item in semantics if item is not None])


class HMMModel(nn.Module):
    def __init__(self, config: Mapping[str, Any], graphs: Mapping[str, PlatformGraph]) -> None:
        super().__init__()
        self.semantic_encoder = HMMSemanticEncoder(config)
        n2v_cfg = config["graph"]["node2vec"]
        model_cfg = config["model"]
        self.graph_encoder = GraphEncoder(
            graphs=graphs,
            social_path=config["paths"]["social_path"],
            input_dim=int(n2v_cfg["dimensions"]),
            output_dim=int(model_cfg["fusion_dim"]),
            fixed_embeddings=bool(n2v_cfg.get("fixed", True)),
            negative_slope=float(model_cfg.get("gat_negative_slope", 0.2)),
        )
        self.domain_discriminator = DomainDiscriminator(
            int(model_cfg["fusion_dim"]), float(model_cfg["discriminator_dropout"])
        )

    def encode_users(self, records: Sequence[ActorRecord]) -> torch.Tensor:
        semantics = self.semantic_encoder(records)
        return self.graph_encoder.forward_batch([r.actor_id for r in records], [r.platform for r in records], semantics)

    @staticmethod
    def score(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return (left.float() * right.float()).sum(dim=-1)

    def discriminate(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.domain_discriminator(embeddings)


def load_checkpoint(model: nn.Module, checkpoint_path: str | Path, device: torch.device) -> None:
    """加载模型权重，兼容 state_dict / model / model_state_dict 包裹格式。"""
    state = torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
    if isinstance(state, dict):
        for key in ("model_state_dict", "model", "state_dict"):
            if key in state:
                state = state[key]
                break
    model.load_state_dict(state)


def train_or_load_social_features(
    graphs: Mapping[str, PlatformGraph],
    social_path: Path,
    params: Mapping[str, Any],
    seed: int,
    force: bool = False,
) -> Path:
    """复用已有 common/social_features.pt，或为各平台训练 Node2Vec 后统一存盘。"""
    social_path = ensure_within_uil(social_path)
    if not force and social_path.is_file():
        return social_path

    from gensim.models import Word2Vec

    dim = int(params["dimensions"])
    walk_length, num_walks = int(params["walk_length"]), int(params["num_walks"])
    payload: dict[str, dict[str, Any]] = {}

    for platform, graph in sorted(graphs.items()):
        rng = random.Random(seed)
        node_ids = list(graph.node_ids)
        walks: list[list[str]] = []
        for _ in range(num_walks):
            rng.shuffle(node_ids)
            for start in node_ids:
                walk = [start]
                while len(walk) < walk_length and (neighbors := graph.adjacency.get(walk[-1], ())):
                    walk.append(rng.choice(neighbors))
                walks.append(walk)

        w2v = Word2Vec(
            sentences=walks, vector_size=dim, window=int(params["window"]),
            min_count=0, sg=1, workers=1, seed=int(seed), epochs=int(params["epochs"]),
        )
        vecs = np.stack([
            w2v.wv[nid] if nid in w2v.wv else np.zeros(dim, dtype=np.float32) for nid in graph.node_ids
        ])
        payload[platform] = {"node_ids": list(graph.node_ids), "vectors": torch.from_numpy(vecs).to(torch.float16)}

    return save_pt_bundle(social_path, payload)
