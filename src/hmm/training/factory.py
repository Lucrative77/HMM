from __future__ import annotations

from pathlib import Path
from typing import Any

from hmm.config import load_model_manifest
from hmm.data.actor_dataset import ActorRepository, load_actor_repository
from hmm.data.graph_loader import PlatformGraph, load_graphs
from hmm.data.pair_dataset import PairRecord, load_pair_splits
from hmm.models.hmm import HMMModel
from hmm.training.node2vec import train_or_load_node2vec


def load_project_data(
    config: dict[str, Any],
    verify_images: bool = True,
) -> tuple[ActorRepository, dict[str, PlatformGraph], dict[str, list[PairRecord]]]:
    actors = load_actor_repository(config, verify_images=verify_images)
    source = config["project"]["source_platform"]
    target = config["project"]["target_platform"]
    pairs = load_pair_splits(config, actors.ids(source), actors.ids(target))
    graphs = load_graphs(config, actors)
    return actors, graphs, pairs


def ensure_node2vec(config: dict[str, Any], graphs: dict[str, PlatformGraph]) -> None:
    output_root = Path(config["paths"]["node2vec_dir"])
    parameters = config["graph"]["node2vec"]
    for platform, graph in graphs.items():
        train_or_load_node2vec(
            graph,
            output_root / f"{platform}.npz",
            parameters,
            int(config["seed"]),
            bool(config["graph"].get("use_edge_weight", False)),
        )


def build_model(
    config: dict[str, Any],
    verify_images: bool = True,
) -> tuple[HMMModel, ActorRepository, dict[str, PlatformGraph], dict[str, list[PairRecord]]]:
    actors, graphs, pairs = load_project_data(config, verify_images=verify_images)
    ensure_node2vec(config, graphs)
    model = HMMModel(config, load_model_manifest(config), graphs)
    return model, actors, graphs, pairs