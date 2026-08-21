from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .actor_dataset import ActorRecord


@dataclass(frozen=True)
class ActorBatch:
    actor_ids: tuple[str, ...]
    records: tuple[ActorRecord, ...]


def collate_actor_records(records: Sequence[ActorRecord]) -> ActorBatch:
    unique: dict[str, ActorRecord] = {}
    for record in records:
        unique.setdefault(record.actor_id, record)
    actor_ids = tuple(unique)
    return ActorBatch(actor_ids=actor_ids, records=tuple(unique[actor_id] for actor_id in actor_ids))