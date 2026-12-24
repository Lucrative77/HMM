from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from config import data_path


@dataclass(frozen=True)
class ActorRecord:
    actor_id: str
    name: str
    platform: str
    text_units: tuple[str, ...]
    image_paths: tuple[Path, ...]
    video_paths: tuple[Path, ...]


class ActorRepository:
    """双平台演员记录索引仓库。"""

    def __init__(self, records: Iterable[ActorRecord]) -> None:
        items = tuple(records)
        by_id = {r.actor_id: r for r in items}
        if len(by_id) != len(items):
            raise ValueError("演员文件中存在重复 actor_id")
        self._records = by_id
        self._platform_ids: dict[str, list[str]] = defaultdict(list)
        for r in items:
            self._platform_ids[r.platform].append(r.actor_id)
        for ids in self._platform_ids.values():
            ids.sort()

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, actor_id: str) -> ActorRecord:
        return self._records[actor_id]

    def ids(self, platform: str | None = None) -> list[str]:
        return sorted(self._records) if platform is None else list(self._platform_ids.get(platform, ()))


def _resolve_media_paths(
    value: object,
    dataset_root: Path,
    source: Path,
    line_number: int,
    field_name: str,
) -> tuple[Path, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{source}:{line_number} {field_name} 必须是路径数组")
    root_resolved = dataset_root.resolve()
    resolved: list[Path] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{source}:{line_number} {field_name} 包含非法路径")
        candidate = Path(item).expanduser()
        path = candidate.resolve() if candidate.is_absolute() else (root_resolved / candidate).resolve()
        try:
            path.relative_to(root_resolved)
        except ValueError as exc:
            raise ValueError(f"{source}:{line_number} 媒体路径越出 Dataset: {path}") from exc
        resolved.append(path)
    return tuple(resolved)


def _load_actor_file(path: Path, expected_platform: str, dataset_root: Path) -> list[ActorRecord]:
    if not path.is_file():
        raise FileNotFoundError(f"演员文件不存在: {path}")
    records: list[ActorRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            actor_id = str(raw["actor_id"]).strip()
            platform = str(raw["platform"]).strip()
            if not actor_id or platform != expected_platform:
                raise ValueError(f"{path}:{line_number} actor_id 或 platform 无效 ({platform} != {expected_platform})")

            texts_raw = raw.get("texts", [])
            text_units = tuple(str(t).strip() for t in texts_raw if str(t).strip()) if isinstance(texts_raw, list) else ()
            images = tuple(p for p in _resolve_media_paths(raw.get("images"), dataset_root, path, line_number, "images") if p.is_file())
            videos = tuple(v for v in _resolve_media_paths(raw.get("videos"), dataset_root, path, line_number, "videos") if v.is_dir() or v.is_file())
            records.append(ActorRecord(actor_id, str(raw.get("name") or "").strip(), platform, text_units, images, videos))
    return records


def _load_translated_texts(trans_dir: Path, platform: str) -> dict[str, list[str]]:
    candidates = [
        trans_dir / "text_units" / f"{platform}_text_units.jsonl",
        trans_dir / f"{platform}_text_units.jsonl",
        trans_dir / f"{platform}_text_translation.jsonl",
        trans_dir / "text_translation.jsonl",
    ]
    unit_file = next((c for c in candidates if c.is_file()), None)
    if unit_file is None:
        raise FileNotFoundError(f"缺少平台 {platform} 翻译文本文件: {candidates}")

    actor_texts: dict[str, list[str]] = {}
    with unit_file.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            actor_id = str(row.get("actor_id") or "").strip()
            if not actor_id.startswith(f"{platform}_"):
                continue
            text = str(row.get("model_text") or row.get("text") or "").strip()
            bucket = actor_texts.setdefault(actor_id, [])
            if text:
                bucket.append(text)
    return actor_texts


def load_actor_repository(config: Mapping[str, Any]) -> ActorRepository:
    """加载双平台演员记录；若配置启用翻译则替换为翻译后文本。"""
    ds_root = Path(config["paths"]["dataset_root"])
    src_p, tgt_p = config["data"]["source_platform"], config["data"]["target_platform"]
    records = _load_actor_file(data_path(config, "source_actors"), src_p, ds_root)
    records.extend(_load_actor_file(data_path(config, "target_actors"), tgt_p, ds_root))

    data_cfg = config.get("data", {})
    trans_dir_str = data_cfg.get("translation_dir")
    if str(data_cfg.get("text_source", "original")).strip().lower() == "translation" and trans_dir_str:
        trans_dir = Path(trans_dir_str).expanduser().resolve()
        if not trans_dir.is_dir():
            raise FileNotFoundError(f"未找到翻译文本目录: {trans_dir}")
        src_map = _load_translated_texts(trans_dir, src_p)
        tgt_map = _load_translated_texts(trans_dir, tgt_p)
        records = [
            replace(r, text_units=tuple((src_map if r.platform == src_p else tgt_map)[r.actor_id]))
            if r.actor_id in (src_map if r.platform == src_p else tgt_map)
            else r
            for r in records
        ]
    return ActorRepository(records)


@dataclass(frozen=True)
class PlatformGraph:
    platform: str
    node_ids: tuple[str, ...]
    adjacency: dict[str, tuple[str, ...]]
    edge_count: int


def _load_platform_graph(path: Path, platform: str, actors: ActorRepository) -> PlatformGraph:
    if not path.is_file():
        raise FileNotFoundError(f"图文件不存在: {path}")
    node_ids = tuple(actors.ids(platform))
    actor_set = set(node_ids)
    adj_sets: dict[str, set[str]] = {aid: set() for aid in node_ids}
    edge_count = 0

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            raw = json.loads(line)
            center = str(raw.get("center_id", "")).strip()
            if center not in actor_set:
                continue
            for raw_nb in raw.get("neighbors", []):
                nb = str(raw_nb).strip()
                if nb in actor_set and nb != center and nb not in adj_sets[center]:
                    adj_sets[center].add(nb)
                    edge_count += 1

    return PlatformGraph(platform, node_ids, {nid: tuple(sorted(nbs)) for nid, nbs in adj_sets.items()}, edge_count)


def load_graphs(config: Mapping[str, Any], actors: ActorRepository) -> dict[str, PlatformGraph]:
    src, tgt = config["data"]["source_platform"], config["data"]["target_platform"]
    return {
        src: _load_platform_graph(data_path(config, "source_edges"), src, actors),
        tgt: _load_platform_graph(data_path(config, "target_edges"), tgt, actors),
    }


@dataclass(frozen=True)
class PairRecord:
    source_id: str
    target_id: str
    label: int

    @property
    def ordered_key(self) -> tuple[str, str]:
        return self.source_id, self.target_id


def _load_pair_file(path: Path, src_set: set[str], tgt_set: set[str]) -> list[PairRecord]:
    if not path.is_file():
        raise FileNotFoundError(f"账户对文件不存在: {path}")
    records: list[PairRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            s_id, t_id, label = str(raw["id1"]).strip(), str(raw["id2"]).strip(), int(raw["label"])
            if s_id not in src_set or t_id not in tgt_set:
                continue
            if label not in (0, 1):
                raise ValueError(f"{path}:{line_number} label 必须为 0 或 1")
            records.append(PairRecord(s_id, t_id, label))
    return records


def load_pair_splits(config: Mapping[str, Any], source_ids: Iterable[str], target_ids: Iterable[str]) -> dict[str, list[PairRecord]]:
    src_set, tgt_set = set(source_ids), set(target_ids)
    splits = {
        "train": _load_pair_file(data_path(config, "train_pairs"), src_set, tgt_set),
        "validation": _load_pair_file(data_path(config, "val_pairs"), src_set, tgt_set),
        "test": _load_pair_file(data_path(config, "test_pairs"), src_set, tgt_set),
    }
    sets = {k: {p.ordered_key for p in v} for k, v in splits.items()}
    if (sets["train"] & sets["validation"]) or (sets["train"] & sets["test"]) or (sets["validation"] & sets["test"]):
        raise ValueError("数据集 train / validation / test 划分存在泄漏！")
    return splits


@dataclass(frozen=True)
class BPRTriplet:
    source_id: str
    positive_target_id: str
    negative_target_ids: tuple[str, ...]


class EpochNegativeSampler:
    """基于显式负例样本按轮构建 BPR 三元组。"""

    def __init__(self, pairs: Sequence[PairRecord], seed: int) -> None:
        self.seed = int(seed)
        self.positives = [p for p in pairs if p.label == 1]
        neg_map: dict[str, set[str]] = defaultdict(set)
        for p in pairs:
            if p.label == 0:
                neg_map[p.source_id].add(p.target_id)
        self.negatives = {k: tuple(sorted(v)) for k, v in neg_map.items()}

    def sample_epoch(self, epoch: int, shuffle: bool = True) -> list[BPRTriplet]:
        rng = random.Random(self.seed + int(epoch))
        positives = list(self.positives)
        if shuffle:
            rng.shuffle(positives)
        return [
            BPRTriplet(p.source_id, p.target_id, self.negatives[p.source_id])
            for p in positives
            if self.negatives.get(p.source_id)
        ]


def batch_triplets(triplets: Sequence[BPRTriplet], batch_size: int) -> Iterable[list[BPRTriplet]]:
    for start in range(0, len(triplets), batch_size):
        yield list(triplets[start : start + batch_size])


def validate_dataset(config: Mapping[str, Any]) -> dict[str, Any]:
    """只读检查数据集存在性、格式、节点对齐与无划分泄漏。"""
    actors = load_actor_repository(config)
    src, tgt = config["data"]["source_platform"], config["data"]["target_platform"]
    graphs = load_graphs(config, actors)
    splits = load_pair_splits(config, actors.ids(src), actors.ids(tgt))
    return {
        "dataset_name": config["data"]["dataset_name"],
        "source_platform": src,
        "target_platform": tgt,
        "source_actor_count": len(actors.ids(src)),
        "target_actor_count": len(actors.ids(tgt)),
        "source_edges": graphs[src].edge_count,
        "target_edges": graphs[tgt].edge_count,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "leakage_check": "PASSED",
    }
