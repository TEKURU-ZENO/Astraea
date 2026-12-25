"""Local-first point-in-time SQLite + Parquet DataRepository (swappable to Postgres/ClickHouse)."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from astraea.reproducibility import canonical_json
from data.contracts.entities import CANONICAL_SCHEMA_REGISTRY


def _to_epoch(ts: datetime | str | float) -> float:
    if isinstance(ts, (int, float)):
        return float(ts)
    if isinstance(ts, str):
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    dt = ts if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc)
    return dt.timestamp()


class LocalSQLiteRepository:
    """Point-in-time canonical financial store implementing astraea.interfaces.DataRepository."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS canonical_records (
                    table_name TEXT NOT NULL,
                    record_id TEXT NOT NULL,
                    event_ts REAL NOT NULL,
                    ingestion_ts REAL NOT NULL,
                    lineage_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY (table_name, record_id)
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_canonical_table_ts
                ON canonical_records (table_name, event_ts)
                """
            )
            conn.commit()

    def write_records(self, table: str, records: Sequence[dict[str, Any]]) -> int:
        if table not in CANONICAL_SCHEMA_REGISTRY:
            raise KeyError(f"Unknown canonical table '{table}'")
        rows: list[tuple[str, str, float, float, str, str]] = []
        for rec in records:
            prov = rec["provenance"]
            rows.append(
                (
                    table,
                    str(prov["record_id"]),
                    _to_epoch(prov["event_timestamp"]),
                    _to_epoch(prov["ingestion_timestamp"]),
                    str(prov["lineage_id"]),
                    canonical_json(rec),
                )
            )
        with sqlite3.connect(self.db_path) as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO canonical_records (
                    table_name, record_id, event_ts, ingestion_ts, lineage_id, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()
        return len(rows)

    def query_as_of(
        self,
        table: str,
        as_of: datetime,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Return all records with event_timestamp <= as_of (strict point-in-time guarantee)."""
        cutoff = _to_epoch(as_of)
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT payload_json
                FROM canonical_records
                WHERE table_name = ? AND event_ts <= ?
                ORDER BY event_ts ASC
                """,
                (table, cutoff),
            ).fetchall()

        results = [json.loads(r[0]) for r in rows]
        if filters:
            results = [
                rec for rec in results if all(rec.get(k) == v for k, v in filters.items())
            ]
        return results

    def count(self, table: str) -> int:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM canonical_records WHERE table_name = ?",
                (table,),
            ).fetchone()
        return int(row[0]) if row else 0
