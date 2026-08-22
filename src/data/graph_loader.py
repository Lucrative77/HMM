from __future__ import annotations

import json
import re
import unicodedata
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
        return sum(not self.adjacency.get(actor_id) for actor_id in self.actor_node_ids)

    @property
    def undirected_edge_count(self) -> int:
        return len(self.weights)

    def to_networkx(self, use_edge_weight: bool = False) -> nx.Graph:
        graph = nx.Graph(platform=self.platform)
        graph.add_nodes_from(self.node_ids)
        for (left, right), weight in self.weights.items():
            graph.add_edge(left, right, weight=weight if use_edge_weight else 1.0)
        return graph


def normalize_name(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).strip().casefold()
    return re.sub(r"\s+", " ", normalized)


def _external_id(platform: str, name: str) -> str:
    return f"ext::{platform}::{normalize_name(name)}"


def _looks_like_actor_id(value: str, platform: str) -> bool:
    return value.startswith(f"{platform}_")


def load_platform_graph(
    path: Path,
    platform: str,
    actors: ActorRepository,
    fields: Mapping[str, str],
    max_neighbors: int,
) -> PlatformGraph:
    if not path.is_file():
        raise FileNotFoundError(f"图文件不存在: {path}")
    actor_ids = tuple(actors.ids(platform))
    actor_set = set(actor_ids)
    name_to_ids: dict[str, list[str]] = {}
    for actor in actors.records(platform):
        name_to_ids.setdefault(normalize_name(actor.name), []).append(actor.actor_id)

    edges: dict[tuple[str, str], float] = {}
    external_nodes: set[str] = set()
    unknown_centers = 0
    unknown_id_neighbors = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            center = str(raw.get(fields["center_id"], "")).strip()
            if center not in actor_set:
                unknown_centers += 1
                continue
            neighbors = raw.get(fields["neighbors"], []) or []
            weights = raw.get(fields.get("weights", "weights"), []) or []
            if not isinstance(neighbors, list) or isinstance(neighbors, (str, bytes)):
                raise ValueError(f"{path}:{line_number} neighbors 必须为数组")
            if not isinstance(weights, list) or isinstance(weights, (str, bytes)):
                raise ValueError(f"{path}:{line_number} weights 必须为数组")
            if weights and len(weights) != len(neighbors):
                raise ValueError(f"{path}:{line_number} neighbors 与 weights 长度不一致")

            candidates: list[tuple[str, float, int]] = []
            for index, raw_neighbor in enumerate(neighbors):
                value = str(raw_neighbor).strip()
                if not value:
                    continue
                if value in actor_set:
                    target = value
                else:
                    matching = name_to_ids.get(normalize_name(value), [])
                    if len(matching) == 1:
                        target = matching[0]
                    elif _looks_like_actor_id(value, platform):
                        unknown_id_neighbors += 1
                        continue
                    else:
                        target = _external_id(platform, value)
                        external_nodes.add(target)
                if target == center:
                    continue
                weight = float(weights[index]) if weights else 1.0
                candidates.append((target, weight, index))

            if len(candidates) > max_neighbors:
                if weights:
                    candidates = sorted(candidates, key=lambda item: (-item[1], item[0]))[:max_neighbors]
                else:
                    candidates = sorted(candidates, key=lambda item: (item[0], item[2]))[:max_neighbors]
            for target, weight, _ in candidates:
                key = tuple(sorted((center, target)))
                edges[key] = max(weight, edges.get(key, float("-inf")))

    all_nodes = tuple(sorted(set(actor_ids) | external_nodes))
    adjacency_sets = {node_id: set() for node_id in all_nodes}
    for left, right in edges:
        left_platform_ok = left.startswith(f"{platform}_") or left.startswith(f"ext::{platform}::")
        right_platform_ok = right.startswith(f"{platform}_") or right.startswith(f"ext::{platform}::")
        if not left_platform_ok or not right_platform_ok:
            raise ValueError(f"图 {platform} 出现跨平台边: {(left, right)}")
        adjacency_sets[left].add(right)
        adjacency_sets[right].add(left)
    adjacency = {node_id: tuple(sorted(values)) for node_id, values in adjacency_sets.items()}
    return PlatformGraph(
        platform=platform,
        node_ids=all_nodes,
        actor_node_ids=actor_ids,
        adjacency=adjacency,
        weights=edges,
        external_nodes=tuple(sorted(external_nodes)),
        unknown_centers=unknown_centers,
        unknown_id_neighbors=unknown_id_neighbors,
    )


def load_graphs(config: Mapping[str, Any], actors: ActorRepository) -> dict[str, PlatformGraph]:
    source = config["project"]["source_platform"]
    target = config["project"]["target_platform"]
    fields = config["fields"]["edge"]
    max_neighbors = int(config["graph"]["max_neighbors"])
    return {
        source: load_platform_graph(data_path(config, "source_edges"), source, actors, fields, max_neighbors),
        target: load_platform_graph(data_path(config, "target_edges"), target, actors, fields, max_neighbors),
    }