"""Local-first Model Registry with mandatory PolicyEngine gates and AuditLedger trails."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel

from governance.audit.ledger import AuditLedger
from governance.policy.engine import ModelStage, PolicyEngine
from research.benchmarks.ledger import BenchmarkEntry


class GovernanceViolationError(PermissionError):
    """Raised when a model lifecycle action violates ASTRAEA governance policy."""


class ModelRecord(BaseModel):
    """Registered versioned model record."""

    model_id: str
    name: str
    version: str
    engine_id: str
    stage: ModelStage
    config_hash: str
    benchmark_run_id: str | None = None
    is_synthetic_only: bool = True
    approved_by: str | None = None
    created_at_utc: datetime
    updated_at_utc: datetime


class ModelRegistry:
    """SQLite-backed Model Registry enforcing Phase 0 governance invariants."""

    def __init__(
        self,
        db_path: Path,
        audit_ledger: AuditLedger,
        policy_engine: PolicyEngine | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.audit = audit_ledger
        self.policy = policy_engine or PolicyEngine()
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS models (
                    model_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    version TEXT NOT NULL,
                    engine_id TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    benchmark_run_id TEXT,
                    is_synthetic_only INTEGER NOT NULL,
                    approved_by TEXT,
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL,
                    UNIQUE(name, version)
                )
                """
            )
            conn.commit()

    def register(
        self,
        name: str,
        version: str,
        engine_id: str,
        config_hash: str,
        actor: str = "researcher",
        is_synthetic_only: bool = True,
    ) -> ModelRecord:
        """Register a new model version in EXPERIMENTAL stage with an audit record."""
        now = datetime.now(timezone.utc)
        model_id = f"mdl_{uuid.uuid4().hex[:12]}"
        record = ModelRecord(
            model_id=model_id,
            name=name,
            version=version,
            engine_id=engine_id,
            stage=ModelStage.EXPERIMENTAL,
            config_hash=config_hash,
            benchmark_run_id=None,
            is_synthetic_only=is_synthetic_only,
            approved_by=None,
            created_at_utc=now,
            updated_at_utc=now,
        )
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO models (
                    model_id, name, version, engine_id, stage, config_hash,
                    benchmark_run_id, is_synthetic_only, approved_by,
                    created_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.model_id,
                    record.name,
                    record.version,
                    record.engine_id,
                    record.stage.value,
                    record.config_hash,
                    record.benchmark_run_id,
                    int(record.is_synthetic_only),
                    record.approved_by,
                    record.created_at_utc.isoformat(),
                    record.updated_at_utc.isoformat(),
                ),
            )
            conn.commit()

        self.audit.append(
            actor=actor,
            action="model.register",
            resource_type="model",
            resource_id=record.model_id,
            details={
                "name": name,
                "version": version,
                "engine_id": engine_id,
                "stage": record.stage.value,
                "config_hash": config_hash,
            },
        )
        return record

    def get(self, model_id: str) -> ModelRecord | None:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT model_id, name, version, engine_id, stage, config_hash,
                       benchmark_run_id, is_synthetic_only, approved_by,
                       created_at_utc, updated_at_utc
                FROM models WHERE model_id = ?
                """,
                (model_id,),
            ).fetchone()
        if row is None:
            return None
        return ModelRecord(
            model_id=row[0],
            name=row[1],
            version=row[2],
            engine_id=row[3],
            stage=ModelStage(row[4]),
            config_hash=row[5],
            benchmark_run_id=row[6],
            is_synthetic_only=bool(row[7]),
            approved_by=row[8],
            created_at_utc=datetime.fromisoformat(row[9]),
            updated_at_utc=datetime.fromisoformat(row[10]),
        )

    def promote(
        self,
        model_id: str,
        target_stage: ModelStage,
        benchmark: BenchmarkEntry | None,
        actor: str,
        human_approver: str | None = None,
        claims_real_world_validity: bool = False,
    ) -> ModelRecord:
        """Promote a registered model only if PolicyEngine approves; audit both blocks and approvals."""
        existing = self.get(model_id)
        if existing is None:
            raise KeyError(f"Model '{model_id}' not found in registry.")

        decision = self.policy.evaluate_model_promotion(
            target_stage=target_stage,
            benchmark=benchmark,
            human_approver=human_approver,
            claims_real_world_validity=claims_real_world_validity,
        )

        if not decision.allowed:
            self.audit.append(
                actor=actor,
                action="model.promote.blocked",
                resource_type="model",
                resource_id=model_id,
                details={
                    "target_stage": target_stage.value,
                    "rule_id": decision.rule_id,
                    "reason": decision.reason,
                },
            )
            raise GovernanceViolationError(f"[{decision.rule_id}] {decision.reason}")

        now = datetime.now(timezone.utc)
        bench_id = benchmark.run_id if benchmark is not None else existing.benchmark_run_id
        synth_only = benchmark.is_synthetic if benchmark is not None else existing.is_synthetic_only
        approver = human_approver or existing.approved_by

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                UPDATE models
                SET stage = ?, benchmark_run_id = ?, is_synthetic_only = ?,
                    approved_by = ?, updated_at_utc = ?
                WHERE model_id = ?
                """,
                (
                    target_stage.value,
                    bench_id,
                    int(synth_only),
                    approver,
                    now.isoformat(),
                    model_id,
                ),
            )
            conn.commit()

        self.audit.append(
            actor=actor,
            action="model.promote.approved",
            resource_type="model",
            resource_id=model_id,
            details={
                "from_stage": existing.stage.value,
                "to_stage": target_stage.value,
                "benchmark_run_id": bench_id,
                "human_approver": approver,
                "rule_id": decision.rule_id,
            },
        )
        updated = self.get(model_id)
        assert updated is not None
        return updated

    def count(self) -> int:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT COUNT(*) FROM models").fetchone()
        return int(row[0]) if row else 0
