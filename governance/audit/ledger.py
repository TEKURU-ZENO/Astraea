"""Tamper-evident SHA-256 hash-chained append-only Audit Ledger (Engine 10 / P6)."""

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

GENESIS_HASH = "0" * 64


class AuditRecord(BaseModel):
    """Single hash-chained audit entry."""

    seq: int
    event_id: str
    timestamp_utc: datetime
    actor: str
    action: str
    resource_type: str
    resource_id: str
    details: dict[str, Any] = Field(default_factory=dict)
    prev_hash: str
    entry_hash: str


def _compute_entry_hash(
    seq: int,
    event_id: str,
    timestamp_iso: str,
    actor: str,
    action: str,
    resource_type: str,
    resource_id: str,
    details: dict[str, Any],
    prev_hash: str,
) -> str:
    body = canonical_json(
        {
            "seq": seq,
            "event_id": event_id,
            "timestamp_utc": timestamp_iso,
            "actor": actor,
            "action": action,
            "resource_type": resource_type,
            "resource_id": resource_id,
            "details": details,
            "prev_hash": prev_hash,
        }
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


class AuditLedger:
    """Append-only SQLite + JSONL tamper-evident audit log."""

    def __init__(self, db_path: Path, jsonl_path: Path | None = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = jsonl_path or self.db_path.with_suffix(".jsonl")
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_events (
                    seq INTEGER PRIMARY KEY,
                    event_id TEXT UNIQUE NOT NULL,
                    timestamp_utc TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL,
                    resource_type TEXT NOT NULL,
                    resource_id TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _last_state(self, conn: sqlite3.Connection) -> tuple[int, str]:
        row = conn.execute(
            "SELECT seq, entry_hash FROM audit_events ORDER BY seq DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return 0, GENESIS_HASH
        return int(row[0]), str(row[1])

    def append(
        self,
        actor: str,
        action: str,
        resource_type: str,
        resource_id: str,
        details: dict[str, Any] | None = None,
    ) -> AuditRecord:
        """Append a new cryptographically chained audit event."""
        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        event_id = f"aud_{uuid.uuid4().hex[:12]}"
        payload_details = details or {}

        with sqlite3.connect(self.db_path) as conn:
            last_seq, prev_hash = self._last_state(conn)
            seq = last_seq + 1
            entry_hash = _compute_entry_hash(
                seq=seq,
                event_id=event_id,
                timestamp_iso=now_iso,
                actor=actor,
                action=action,
                resource_type=resource_type,
                resource_id=resource_id,
                details=payload_details,
                prev_hash=prev_hash,
            )
            conn.execute(
                """
                INSERT INTO audit_events (
                    seq, event_id, timestamp_utc, actor, action,
                    resource_type, resource_id, details_json, prev_hash, entry_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    seq,
                    event_id,
                    now_iso,
                    actor,
                    action,
                    resource_type,
                    resource_id,
                    canonical_json(payload_details),
                    prev_hash,
                    entry_hash,
                ),
            )
            conn.commit()

        record = AuditRecord(
            seq=seq,
            event_id=event_id,
            timestamp_utc=now,
            actor=actor,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            details=payload_details,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
        )
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(canonical_json(record.model_dump(mode="json")) + "\n")
        return record

    def verify_chain(self) -> tuple[bool, list[str]]:
        """Verify end-to-end cryptographic hash chain integrity across all stored events."""
        errors: list[str] = []
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT seq, event_id, timestamp_utc, actor, action,
                       resource_type, resource_id, details_json, prev_hash, entry_hash
                FROM audit_events
                ORDER BY seq ASC
                """
            ).fetchall()

        expected_prev = GENESIS_HASH
        expected_seq = 1
        for row in rows:
            (
                seq,
                event_id,
                timestamp_iso,
                actor,
                action,
                resource_type,
                resource_id,
                details_json,
                prev_hash,
                entry_hash,
            ) = row

            if seq != expected_seq:
                errors.append(f"Sequence gap or reorder at seq={seq} (expected {expected_seq}).")
            if prev_hash != expected_prev:
                errors.append(
                    f"Broken chain link at seq={seq}: prev_hash={prev_hash[:12]} != expected={expected_prev[:12]}."
                )

            recomputed = _compute_entry_hash(
                seq=seq,
                event_id=event_id,
                timestamp_iso=timestamp_iso,
                actor=actor,
                action=action,
                resource_type=resource_type,
                resource_id=resource_id,
                details=json.loads(details_json),
                prev_hash=prev_hash,
            )
            if recomputed != entry_hash:
                errors.append(f"Tampered payload detected at seq={seq} (event_id={event_id}).")

            expected_prev = entry_hash
            expected_seq = seq + 1

        return len(errors) == 0, errors

    def count(self) -> int:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT COUNT(*) FROM audit_events").fetchone()
        return int(row[0]) if row else 0
