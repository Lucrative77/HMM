from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from .actor_dataset import ActorRepository
from .frame_loader import discover_ordered_frames
from .graph_loader import PlatformGraph
from .pair_dataset import PairRecord


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pair_split_fingerprints(
    splits: Mapping[str, Sequence[PairRecord]],
) -> dict[str, str]:
    """生成顺序敏感的划分指纹，用于阻止旧 checkpoint 混用新划分。"""

    fingerprints: dict[str, str] = {}
    for name, records in splits.items():
        digest = hashlib.sha256()
        for record in records:
            digest.update(record.source_id.encode("utf-8"))
            digest.update(b"\0")
            digest.update(record.target_id.encode("utf-8"))
            digest.update(b"\0")
            digest.update(str(record.label).encode("ascii"))
            digest.update(b"\n")
        fingerprints[name] = digest.hexdigest()
    return fingerprints


def build_schema_report(config: Mapping[str, Any]) -> dict[str, Any]:
    report: dict[str, Any] = {
        "dataset_name": config["project"]["dataset_name"],
        "source_platform": config["project"]["source_platform"],
        "target_platform": config["project"]["target_platform"],
        "field_mapping": config["fields"],
        "files": {},
    }
    root = Path(config["project"]["data_root"])
    for key in (
        "source_actors",
        "target_actors",
        "source_edges",
        "target_edges",
        "groundtruth_pairs",
        "train_pairs",
        "val_pairs",
        "test_pairs",
    ):
        path_value = config["paths"][key]
        path = (root / path_value).resolve() if not Path(path_value).is_absolute() else Path(path_value)
        first_record: dict[str, Any] | None = None
        line_count = 0
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                line_count += 1
                if first_record is None:
                    first_record = json.loads(line)
        report["files"][key] = {
            "path": str(path),
            "records": line_count,
            "sha256": _file_sha256(path),
            "fields": sorted(first_record) if isinstance(first_record, dict) else [],
            "field_types": {
                field: type(value).__name__ for field, value in (first_record or {}).items()
            },
        }
    return report


def _split_pair_analysis(splits: Mapping[str, Sequence[PairRecord]]) -> dict[str, Any]:
    duplicate_pairs: dict[str, list[tuple[str, str]]] = {}
    pair_sets: dict[str, set[tuple[str, str]]] = {}
    unordered_sets: dict[str, set[tuple[str, str]]] = {}
    identity_sets: dict[str, set[str]] = {}
    labels_by_pair: dict[tuple[str, str], set[int]] = defaultdict(set)
    counts: dict[str, Any] = {}
    for name, records in splits.items():
        ordered = [record.ordered_key for record in records]
        counter = Counter(ordered)
        duplicate_pairs[name] = [pair for pair, count in counter.items() if count > 1]
        pair_sets[name] = set(ordered)
        unordered_sets[name] = {record.unordered_key for record in records}
        identity_sets[name] = {
            actor_id
            for record in records
            for actor_id in (record.source_id, record.target_id)
        }
        label_counts = Counter(record.label for record in records)
        counts[name] = {
            "positive": label_counts[1],
            "negative": label_counts[0],
            "total": len(records),
        }
        for record in records:
            labels_by_pair[record.unordered_key].add(record.label)

    cross_split: dict[str, list[tuple[str, str]]] = {}
    cross_split_identities: dict[str, list[str]] = {}
    names = list(splits)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            key = f"{left}__{right}"
            cross_split[key] = sorted(unordered_sets[left] & unordered_sets[right])
            cross_split_identities[key] = sorted(identity_sets[left] & identity_sets[right])
    conflicts = sorted(pair for pair, labels in labels_by_pair.items() if len(labels) > 1)
    total_records = sum(item["total"] for item in counts.values())
    total_positives = sum(item["positive"] for item in counts.values())
    split_ratios = {
        name: {
            "records": values["total"] / total_records if total_records else 0.0,
            "positive_identities": (
                values["positive"] / total_positives if total_positives else 0.0
            ),
            "positive_fraction_within_split": (
                values["positive"] / values["total"] if values["total"] else 0.0
            ),
        }
        for name, values in counts.items()
    }
    return {
        "counts": counts,
        "ratios": split_ratios,
        "fingerprints": pair_split_fingerprints(splits),
        "duplicates_within_split": duplicate_pairs,
        "cross_split_unordered_overlaps": cross_split,
        "cross_split_identity_overlaps": cross_split_identities,
        "conflicting_labels": conflicts,
        "has_leakage": (
            any(duplicate_pairs.values())
            or any(cross_split.values())
            or any(cross_split_identities.values())
            or bool(conflicts)
        ),
    }


def build_integrity_report(
    actors: ActorRepository,
    graphs: Mapping[str, PlatformGraph],
    splits: Mapping[str, Sequence[PairRecord]],
) -> dict[str, Any]:
    platforms: dict[str, Any] = {}
    actor_modalities: dict[str, Any] = {}
    for platform, graph in graphs.items():
        records = actors.records(platform)
        missing_text = missing_images = missing_videos = 0
        invalid_images = invalid_videos = 0
        declared_frames = 0
        videos_without_frames = 0
        for record in records:
            if not record.text_units:
                missing_text += 1
            if not record.image_paths:
                missing_images += 1
            if not record.video_paths:
                missing_videos += 1
            invalid_images += len(record.invalid_image_paths)
            invalid_videos += len(record.invalid_video_paths)
            valid_video_count = 0
            valid_frame_count = 0
            for video in record.video_paths:
                frames = discover_ordered_frames(video)
                declared_frames += len(frames)
                valid_frame_count += len(frames)
                if frames:
                    valid_video_count += 1
                else:
                    videos_without_frames += 1
            actor_modalities[record.actor_id] = {
                "text_units": len(record.text_units),
                "valid_images": len(record.image_paths),
                "valid_videos": valid_video_count,
                "frame_files": valid_frame_count,
                "truncated_text_units": record.truncated_text_units,
            }
        count = len(records)
        platforms[platform] = {
            "accounts": count,
            "missing_text_accounts": missing_text,
            "missing_image_accounts": missing_images,
            "missing_video_accounts": missing_videos,
            "missing_text_ratio": missing_text / count if count else 0.0,
            "missing_image_ratio": missing_images / count if count else 0.0,
            "missing_video_ratio": missing_videos / count if count else 0.0,
            "invalid_image_paths": invalid_images,
            "invalid_video_paths": invalid_videos,
            "frame_files": declared_frames,
            "videos_without_frames": videos_without_frames,
            "graph_nodes": len(graph.node_ids),
            "graph_actor_nodes": len(graph.actor_node_ids),
            "graph_directed_edges": graph.edge_count,
            "graph_undirected_edges": graph.undirected_edge_count,
            "isolated_actor_nodes": graph.isolated_actor_count,
            "external_nodes": len(graph.external_nodes),
            "unknown_centers": graph.unknown_centers,
            "unknown_id_neighbors": graph.unknown_id_neighbors,
        }
    pair_analysis = _split_pair_analysis(splits)
    return {
        "account_ids_unique": len(actors.ids()) == len(set(actors.ids())),
        "platforms": platforms,
        "pairs": pair_analysis,
        "actor_modalities": actor_modalities,
    }


def assert_no_pair_leakage(splits: Mapping[str, Sequence[PairRecord]]) -> None:
    analysis = _split_pair_analysis(splits)
    if analysis["has_leakage"]:
        raise ValueError(
            "账户对划分存在身份泄漏、重复或标签冲突；"
            "详见 data_integrity_report.json 的 pairs 字段"
        )


def write_reports(schema: Mapping[str, Any], integrity: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in (
        ("data_schema_report.json", schema),
        ("data_integrity_report.json", integrity),
    ):
        with (output_dir / name).open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
