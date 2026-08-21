from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import nn

from hmm.data.graph_loader import PlatformGraph


class LocalGraphAttention(nn.Module):
    def __init__(self, dimension: int, negative_slope: float = 0.2) -> None:
        super().__init__()
        self.attention = nn.Parameter(torch.empty(2 * dimension))
        self.activation = nn.LeakyReLU(negative_slope)
        nn.init.xavier_uniform_(self.attention.view(1, -1))

    def forward(self, center: torch.Tensor, neighbors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if neighbors.numel() == 0:
            return center, torch.ones(1, device=center.device, dtype=center.dtype)
        candidates = torch.cat((center.unsqueeze(0), neighbors), dim=0)
        repeated_center = center.unsqueeze(0).expand(candidates.shape[0], -1)
        logits = self.activation(torch.cat((repeated_center, candidates), dim=-1) @ self.attention)
        weights = torch.softmax(logits, dim=0)
        return (weights.unsqueeze(-1) * candidates).sum(dim=0), weights


class GraphEncoder(nn.Module):
    def __init__(
        self,
        graphs: Mapping[str, PlatformGraph],
        node2vec_paths: Mapping[str, str | Path],
        input_dim: int,
        output_dim: int,
        fixed_embeddings: bool = True,
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        node_ids: list[str] = []
        vectors: list[np.ndarray] = []
        self.graphs = dict(graphs)
        missing_nodes: list[str] = []
        for platform in sorted(graphs):
            path = Path(node2vec_paths[platform])
            if not path.is_file():
                raise FileNotFoundError(f"Node2Vec 向量不存在: {path}")
            payload = np.load(path, allow_pickle=False)
            ids = [str(value) for value in payload["node_ids"].tolist()]
            matrix = np.asarray(payload["vectors"], dtype=np.float32)
            if matrix.ndim != 2 or matrix.shape[1] != input_dim:
                raise ValueError(f"{path} Node2Vec 维度应为 {input_dim}，实际 {matrix.shape}")
            by_id = {node_id: matrix[index] for index, node_id in enumerate(ids)}
            for node_id in graphs[platform].node_ids:
                node_ids.append(node_id)
                vector = by_id.get(node_id)
                if vector is None:
                    missing_nodes.append(node_id)
                    vector = np.zeros(input_dim, dtype=np.float32)
                vectors.append(vector)
        self.node_index = {node_id: index for index, node_id in enumerate(node_ids)}
        tensor = torch.from_numpy(np.stack(vectors))
        if fixed_embeddings:
            self.register_buffer("node2vec", tensor)
        else:
            self.node2vec = nn.Parameter(tensor)
        self.missing_node2vec_nodes = tuple(missing_nodes)
        self.structure_projection = nn.Sequential(nn.Linear(input_dim, output_dim), nn.LeakyReLU(negative_slope))
        self.local_attention = LocalGraphAttention(output_dim, negative_slope)

    def structural(self, node_ids: Sequence[str]) -> torch.Tensor:
        indices = torch.tensor([self.node_index[node_id] for node_id in node_ids], device=self.node2vec.device)
        return self.structure_projection(self.node2vec[indices])

    def forward_actor(self, actor_id: str, platform: str, semantic: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        graph = self.graphs[platform]
        center_structure = self.structural([actor_id])[0]
        center = semantic + center_structure
        neighbor_ids = graph.adjacency.get(actor_id, ())
        if not neighbor_ids:
            return center, torch.ones(1, device=center.device, dtype=center.dtype)
        neighbor_structure = self.structural(neighbor_ids)
        return self.local_attention(center, neighbor_structure)

    def forward_batch(
        self,
        actor_ids: Sequence[str],
        platforms: Sequence[str],
        semantics: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        outputs: list[torch.Tensor] = []
        weights: list[torch.Tensor] = []
        for actor_id, platform, semantic in zip(actor_ids, platforms, semantics, strict=True):
            output, attention = self.forward_actor(actor_id, platform, semantic)
            outputs.append(output)
            weights.append(attention)
        return torch.stack(outputs), weights