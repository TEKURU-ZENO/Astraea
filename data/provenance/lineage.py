"""Dataset provenance and transformation lineage tracker (P1 Data Plane)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from astraea.reproducibility import canonical_json


class LineageRecord(BaseModel):
    lineage_id: str = Field(default_factory=lambda: f"lin_{uuid.uuid4().hex[:12]}")
    dataset_id: str
    stage: str
    transform_name: str
    parent_lineage_ids: list[str] = Field(default_factory=list)
    record_count: int
    content_hash: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class LineageTracker:
    """SQLite-backed dataset provenance graph linking raw sources to features and models."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS data_lineage (
                    lineage_id TEXT PRIMARY KEY,
                    dataset_id TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    transform_name TEXT NOT NULL,
                    parent_ids_json TEXT NOT NULL,
                    record_count INTEGER NOT NULL,
                    content_hash TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                )
                """
            )
            conn.commit()

    @staticmethod
    def hash_records(records: list[dict[str, Any]]) -> str:
        h = hashlib.sha256()
        for rec in records:
            h.update(canonical_json(rec).encode("utf-8"))
        return h.hexdigest()

    def register(
        self,
        dataset_id: str,
        stage: str,
        transform_name: str,
        record_count: int,
        content_hash: str,
        parent_lineage_ids: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> LineageRecord:
        rec = LineageRecord(
            dataset_id=dataset_id,
            stage=stage,
            transform_name=transform_name,
            parent_lineage_ids=parent_lineage_ids or [],
            record_count=record_count,
            content_hash=content_hash,
            metadata=metadata or {},
        )
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO data_lineage (
                    lineage_id, dataset_id, stage, transform_name,
                    parent_ids_json, record_count, content_hash,
                    metadata_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.lineage_id,
                    rec.dataset_id,
                    rec.stage,
                    rec.transform_name,
                    json.dumps(rec.parent_lineage_ids),
                    rec.record_count,
                    rec.content_hash,
                    canonical_json(rec.metadata),
                    rec.created_at_utc.isoformat(),
                ),
            )
            conn.commit()
        return rec

    def get(self, lineage_id: str) -> LineageRecord | None:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT lineage_id, dataset_id, stage, transform_name,
                       parent_ids_json, record_count, content_hash,
                       metadata_json, created_at_utc
                FROM data_lineage WHERE lineage_id = ?
                """,
                (lineage_id,),
            ).fetchone()
        if row is None:
            return None
        return LineageRecord(
            lineage_id=row[0],
            dataset_id=row[1],
            stage=row[2],
            transform_name=row[3],
            parent_lineage_ids=json.loads(row[4]),
            record_count=int(row[5]),
            content_hash=row[6],
            metadata=json.loads(row[7]),
            created_at_utc=datetime.fromisoformat(row[8]),
        )

    def ancestors(self, lineage_id: str) -> list[LineageRecord]:
        """Traverse lineage DAG upward to recover full provenance chain."""
        visited: set[str] = set()
        stack = [lineage_id]
        chain: list[LineageRecord] = []
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            node = self.get(cur)
            if node is None:
                continue
            chain.append(node)
            stack.extend(node.parent_lineage_ids)
        return chain
