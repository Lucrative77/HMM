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
    return {
        "train": load_pair_file(data_path(config, "train_pairs"), fields, source_ids, target_ids),
        "validation": load_pair_file(data_path(config, "val_pairs"), fields, source_ids, target_ids),
        "test": load_pair_file(data_path(config, "test_pairs"), fields, source_ids, target_ids),
    }