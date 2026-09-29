from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import torch
from torch.utils.data import Dataset

from utils.config import data_path


@dataclass(frozen=True)
class PairRecord:
    source_id: str
    target_id: str
    label: int

    @property
    def ordered_key(self) -> tuple[str, str]:
        return self.source_id, self.target_id

    @property
    def unordered_key(self) -> tuple[str, str]:
        return tuple(sorted((self.source_id, self.target_id)))


class PairDataset(Dataset[PairRecord]):
    def __init__(self, records: Sequence[PairRecord]):
        self.records = tuple(records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> PairRecord:
        return self.records[index]


def collate_pairs(records: Sequence[PairRecord]) -> dict[str, object]:
    return {
        "source_ids": [record.source_id for record in records],
        "target_ids": [record.target_id for record in records],
        "labels": torch.tensor([record.label for record in records], dtype=torch.long),
    }


def load_pair_file(
    path: Path,
    fields: Mapping[str, str],
    source_ids: Iterable[str],
    target_ids: Iterable[str],
) -> list[PairRecord]:
    if not path.is_file():
        raise FileNotFoundError(f"账户对文件不存在: {path}")
    source_set, target_set = set(source_ids), set(target_ids)
    records: list[PairRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            source_id = str(raw[fields["source_id"]]).strip()
            target_id = str(raw[fields["target_id"]]).strip()
            label = int(raw[fields["label"]])
            if source_id not in source_set:
                raise ValueError(f"{path}:{line_number} 未知源账户 {source_id}")
            if target_id not in target_set:
                raise ValueError(f"{path}:{line_number} 未知目标账户 {target_id}")
            if label not in (0, 1):
                raise ValueError(f"{path}:{line_number} label 必须为 0 或 1")
            records.append(PairRecord(source_id, target_id, label))
    return records


def load_pair_splits(config: Mapping[str, object], source_ids: Iterable[str], target_ids: Iterable[str]) -> dict[str, list[PairRecord]]:
    fields = config["fields"]["pair"]
    source_id_list = list(source_ids)
    target_id_list = list(target_ids)
    splits = {
        "train": load_pair_file(data_path(config, "train_pairs"), fields, source_id_list, target_id_list),
        "validation": load_pair_file(data_path(config, "val_pairs"), fields, source_id_list, target_id_list),
        "test": load_pair_file(data_path(config, "test_pairs"), fields, source_id_list, target_id_list),
    }
    _validate_splits_against_groundtruth(config, splits, source_id_list, target_id_list)
    return splits


def _load_groundtruth(
    path: Path,
    fields: Mapping[str, str],
    source_ids: Iterable[str],
    target_ids: Iterable[str],
) -> set[tuple[str, str]]:
    source_set, target_set = set(source_ids), set(target_ids)
    groundtruth: set[tuple[str, str]] = set()
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            source_id = str(raw[fields["source_id"]]).strip()
            target_id = str(raw[fields["target_id"]]).strip()
            label = int(raw[fields["label"]])
            if source_id not in source_set or target_id not in target_set:
                raise ValueError(
                    f"{path}:{line_number} groundtruth 包含未知人物: {(source_id, target_id)}"
                )
            if label != 1:
                raise ValueError(f"{path}:{line_number} groundtruth 只能包含 label=1")
            pair = (source_id, target_id)
            if pair in groundtruth:
                raise ValueError(f"{path}:{line_number} groundtruth 存在重复身份对: {pair}")
            groundtruth.add(pair)
    return groundtruth


def _validate_splits_against_groundtruth(
    config: Mapping[str, object],
    splits: Mapping[str, Sequence[PairRecord]],
    source_ids: Iterable[str],
    target_ids: Iterable[str],
) -> None:
    groundtruth_fields = config["fields"].get("groundtruth")
    if not isinstance(groundtruth_fields, Mapping):
        raise ValueError("fields.groundtruth 必须提供 source_id、target_id 和 label")
    groundtruth = _load_groundtruth(
        data_path(config, "groundtruth_pairs"),
        groundtruth_fields,
        source_ids,
        target_ids,
    )
    split_positives: set[tuple[str, str]] = set()
    for split_name, records in splits.items():
        positive_count = sum(record.label == 1 for record in records)
        negative_count = sum(record.label == 0 for record in records)
        if positive_count != negative_count:
            raise ValueError(
                f"{split_name} 必须保持正负样本 1:1，实际为 {positive_count}:{negative_count}"
            )
        for record in records:
            pair = record.ordered_key
            if record.label == 1:
                if pair not in groundtruth:
                    raise ValueError(f"{split_name} 正样本不在 groundtruth 中: {pair}")
                split_positives.add(pair)
            elif pair in groundtruth:
                raise ValueError(f"{split_name} 将 groundtruth 身份对错误标为负样本: {pair}")
    if split_positives != groundtruth:
        missing = sorted(groundtruth - split_positives)[:10]
        extra = sorted(split_positives - groundtruth)[:10]
        raise ValueError(
            "train/val/test 的全部正样本必须恰好覆盖 groundtruth；"
            f"缺失示例={missing}，额外示例={extra}"
        )
