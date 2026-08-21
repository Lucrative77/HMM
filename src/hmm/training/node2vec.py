from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from gensim.models import Word2Vec

from hmm.data.graph_loader import PlatformGraph


def _transition_weights(
    graph: PlatformGraph,
    previous: str | None,
    current: str,
    neighbors: list[str],
    p: float,
    q: float,
    use_edge_weight: bool,
) -> list[float]:
    weights: list[float] = []
    previous_neighbors = set(graph.adjacency.get(previous, ())) if previous is not None else set()
    for neighbor in neighbors:
        edge = tuple(sorted((current, neighbor)))
        edge_weight = graph.weights.get(edge, 1.0) if use_edge_weight else 1.0
        if previous is None:
            bias = 1.0
        elif neighbor == previous:
            bias = 1.0 / p
        elif neighbor in previous_neighbors:
            bias = 1.0
        else:
            bias = 1.0 / q
        weights.append(max(edge_weight * bias, 1.0e-12))
    return weights


def generate_walks(
    graph: PlatformGraph,
    walk_length: int,
    num_walks: int,
    p: float,
    q: float,
    seed: int,
    use_edge_weight: bool,
) -> list[list[str]]:
    rng = random.Random(seed)
    node_ids = list(graph.node_ids)
    walks: list[list[str]] = []
    for _ in range(num_walks):
        rng.shuffle(node_ids)
        for start in node_ids:
            walk = [start]
            while len(walk) < walk_length:
                current = walk[-1]
                neighbors = list(graph.adjacency.get(current, ()))
                if not neighbors:
                    break
                previous = walk[-2] if len(walk) > 1 else None
                weights = _transition_weights(graph, previous, current, neighbors, p, q, use_edge_weight)
                walk.append(rng.choices(neighbors, weights=weights, k=1)[0])
            walks.append(walk)
    return walks


def _metadata(graph: PlatformGraph, params: Mapping[str, Any], seed: int, use_edge_weight: bool) -> dict[str, Any]:
    return {
        "platform": graph.platform,
        "node_count": len(graph.node_ids),
        "edge_count": graph.undirected_edge_count,
        "node_ids": list(graph.node_ids),
        "seed": int(seed),
        "use_edge_weight": bool(use_edge_weight),
        "parameters": dict(params),
    }


def train_or_load_node2vec(
    graph: PlatformGraph,
    output_path: Path,
    params: Mapping[str, Any],
    seed: int,
    use_edge_weight: bool,
    force: bool = False,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = output_path.with_suffix(".json")
    expected = _metadata(graph, params, seed, use_edge_weight)
    if not force and output_path.is_file() and metadata_path.is_file():
        with metadata_path.open("r", encoding="utf-8") as handle:
            existing = json.load(handle)
        if existing == expected:
            return output_path

    walks = generate_walks(
        graph=graph,
        walk_length=int(params["walk_length"]),
        num_walks=int(params["num_walks"]),
        p=float(params["p"]),
        q=float(params["q"]),
        seed=int(seed),
        use_edge_weight=use_edge_weight,
    )
    model = Word2Vec(
        sentences=walks,
        vector_size=int(params["dimensions"]),
        window=int(params["window"]),
        min_count=0,
        sg=1,
        workers=int(params.get("workers", 1)),
        seed=int(seed),
        epochs=int(params["epochs"]),
    )
    vectors = np.stack([model.wv[node_id] for node_id in graph.node_ids]).astype(np.float32)
    isolated = np.array([not graph.adjacency.get(node_id) for node_id in graph.node_ids])
    vectors[isolated] = 0.0
    np.savez_compressed(output_path, node_ids=np.asarray(graph.node_ids), vectors=vectors)
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(expected, handle, ensure_ascii=False, indent=2)
    return output_path