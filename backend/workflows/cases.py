"""Human-in-the-Loop Investigation Case Management Store (Phase 10 / Governance)."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from governance.audit.ledger import AuditLedger


class InvestigationCaseRecord(BaseModel):
    case_id: str
    entity_id: str
    trigger_engine: str
    priority_score: float
    risk_summary: str
    status: Literal["open", "in_review", "escalated", "closed_confirmed", "closed_false_positive"]
    assigned_investigator: str | None = None
    disposition_notes: str = ""
    evidence: dict[str, Any] = Field(default_factory=dict)
    created_at_utc: datetime
    updated_at_utc: datetime


class CaseManagementStore:
    """SQLite-backed case workflow recording investigator dispositions into the AuditLedger."""

    def __init__(self, db_path: Path, audit_ledger: AuditLedger) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.audit = audit_ledger
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS investigation_cases (
                    case_id TEXT PRIMARY KEY,
                    entity_id TEXT NOT NULL,
                    trigger_engine TEXT NOT NULL,
                    priority_score REAL NOT NULL,
                    risk_summary TEXT NOT NULL,
                    status TEXT NOT NULL,
                    assigned_investigator TEXT,
                    disposition_notes TEXT NOT NULL,
                    evidence_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def create_case(
        self,
        entity_id: str,
        trigger_engine: str,
        priority_score: float,
        risk_summary: str,
        evidence: dict[str, Any] | None = None,
        actor: str = "orchestrator",
    ) -> InvestigationCaseRecord:
        now = datetime.now(timezone.utc)
        rec = InvestigationCaseRecord(
            case_id=f"case_{uuid.uuid4().hex[:10]}",
            entity_id=entity_id,
            trigger_engine=trigger_engine,
            priority_score=round(float(priority_score), 4),
            risk_summary=risk_summary,
            status="open",
            evidence=evidence or {},
            created_at_utc=now,
            updated_at_utc=now,
        )
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO investigation_cases (
                    case_id, entity_id, trigger_engine, priority_score, risk_summary,
                    status, assigned_investigator, disposition_notes, evidence_json,
                    created_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.case_id,
                    rec.entity_id,
                    rec.trigger_engine,
                    rec.priority_score,
                    rec.risk_summary,
                    rec.status,
                    rec.assigned_investigator,
                    rec.disposition_notes,
                    json.dumps(rec.evidence),
                    rec.created_at_utc.isoformat(),
                    rec.updated_at_utc.isoformat(),
                ),
            )
            conn.commit()

        self.audit.append(
            actor=actor,
            action="case.create",
            resource_type="investigation_case",
            resource_id=rec.case_id,
            details={"entity_id": entity_id, "trigger_engine": trigger_engine, "priority": rec.priority_score},
        )
        return rec

    def list_cases(self, limit: int = 50) -> list[InvestigationCaseRecord]:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT case_id, entity_id, trigger_engine, priority_score, risk_summary,
                       status, assigned_investigator, disposition_notes, evidence_json,
                       created_at_utc, updated_at_utc
                FROM investigation_cases
                ORDER BY created_at_utc DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            InvestigationCaseRecord(
                case_id=r[0],
                entity_id=r[1],
                trigger_engine=r[2],
                priority_score=float(r[3]),
                risk_summary=r[4],
                status=r[5],
                assigned_investigator=r[6],
                disposition_notes=r[7],
                evidence=json.loads(r[8]),
                created_at_utc=datetime.fromisoformat(r[9]),
                updated_at_utc=datetime.fromisoformat(r[10]),
            )
            for r in rows
        ]

    def disposition_case(
        self,
        case_id: str,
        new_status: Literal["in_review", "escalated", "closed_confirmed", "closed_false_positive"],
        investigator: str,
        notes: str,
    ) -> InvestigationCaseRecord:
        now = datetime.now(timezone.utc)
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                """
                UPDATE investigation_cases
                SET status = ?, assigned_investigator = ?, disposition_notes = ?, updated_at_utc = ?
                WHERE case_id = ?
                """,
                (new_status, investigator, notes, now.isoformat(), case_id),
            )
            conn.commit()
            if cur.rowcount == 0:
                raise KeyError(f"Case '{case_id}' not found.")

        self.audit.append(
            actor=investigator,
            action="case.disposition",
            resource_type="investigation_case",
            resource_id=case_id,
            details={"new_status": new_status, "notes": notes},
        )
        matches = [c for c in self.list_cases(limit=200) if c.case_id == case_id]
        assert matches
        return matches[0]
