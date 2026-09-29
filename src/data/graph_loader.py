from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import networkx as nx

from utils.config import data_path

from .actor_dataset import ActorRepository


@dataclass(frozen=True)
class PlatformGraph:
    platform: str
    node_ids: tuple[str, ...]
    actor_node_ids: tuple[str, ...]
    adjacency: dict[str, tuple[str, ...]]
    weights: dict[tuple[str, str], float]
    external_nodes: tuple[str, ...]
    unknown_centers: int
    unknown_id_neighbors: int

    @property
    def isolated_actor_count(self) -> int:
        connected = {node_id for edge in self.weights for node_id in edge}
        return sum(actor_id not in connected for actor_id in self.actor_node_ids)

    @property
    def edge_count(self) -> int:
        return len(self.weights)

    @property
    def undirected_edge_count(self) -> int:
        return len({frozenset((left, right)) for left, right in self.weights})

    def to_networkx(self, use_edge_weight: bool = False) -> nx.DiGraph:
        graph = nx.DiGraph(platform=self.platform)
        graph.add_nodes_from(self.node_ids)
        for (left, right), weight in self.weights.items():
            graph.add_edge(left, right, weight=weight if use_edge_weight else 1.0)
        return graph


def load_platform_graph(
    path: Path,
    platform: str,
    actors: ActorRepository,
    fields: Mapping[str, str],
) -> PlatformGraph:
    if not path.is_file():
        raise FileNotFoundError(f"图文件不存在: {path}")
    actor_ids = tuple(actors.ids(platform))
    actor_set = set(actor_ids)

    edges: dict[tuple[str, str], float] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            center = str(raw.get(fields["center_id"], "")).strip()
            if center not in actor_set:
                raise ValueError(f"{path}:{line_number} center_id 不在当前平台 actors.jsonl 中: {center!r}")
            neighbors = raw.get(fields["neighbors"])
            weights = raw.get(fields.get("weights", "weights"))
            if not isinstance(neighbors, list) or isinstance(neighbors, (str, bytes)):
                raise ValueError(f"{path}:{line_number} neighbors 必须为数组")
            if not isinstance(weights, list) or isinstance(weights, (str, bytes)):
                raise ValueError(f"{path}:{line_number} weights 必须为数组")
            if len(weights) != len(neighbors):
                raise ValueError(f"{path}:{line_number} neighbors 与 weights 长度不一致")

            for index, raw_neighbor in enumerate(neighbors):
                if not isinstance(raw_neighbor, str) or not raw_neighbor.strip():
                    raise ValueError(f"{path}:{line_number} neighbors[{index}] 必须是人物 ID")
                target = raw_neighbor.strip()
                if target not in actor_set:
                    raise ValueError(
                        f"{path}:{line_number} neighbors[{index}] 不在当前平台 actors.jsonl 中: "
                        f"{target!r}；图结构不能使用姓名或外部节点"
                    )
                if target == center:
                    raise ValueError(f"{path}:{line_number} 不允许自环: {center}")
                try:
                    weight = float(weights[index])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{path}:{line_number} weights[{index}] 必须是数值") from exc
                key = (center, target)
                edges[key] = max(weight, edges.get(key, float("-inf")))

    all_nodes = tuple(sorted(actor_ids))
    adjacency_sets = {node_id: set() for node_id in all_nodes}
    for left, right in edges:
        left_platform_ok = left.startswith(f"{platform}_")
        right_platform_ok = right.startswith(f"{platform}_")
        if not left_platform_ok or not right_platform_ok:
            raise ValueError(f"图 {platform} 出现跨平台边: {(left, right)}")
        adjacency_sets[left].add(right)
    adjacency = {node_id: tuple(sorted(values)) for node_id, values in adjacency_sets.items()}
    return PlatformGraph(
        platform=platform,
        node_ids=all_nodes,
        actor_node_ids=actor_ids,
        adjacency=adjacency,
        weights=edges,
        external_nodes=(),
        unknown_centers=0,
        unknown_id_neighbors=0,
    )


def load_graphs(config: Mapping[str, Any], actors: ActorRepository) -> dict[str, PlatformGraph]:
    source = config["project"]["source_platform"]
    target = config["project"]["target_platform"]
    fields = config["fields"]["edge"]
    return {
        source: load_platform_graph(data_path(config, "source_edges"), source, actors, fields),
        target: load_platform_graph(data_path(config, "target_edges"), target, actors, fields),
    }
