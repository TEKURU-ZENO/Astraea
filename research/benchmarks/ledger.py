"""Append-only SQLite + JSONL scientific Benchmark Ledger with mandatory control enforcement."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, model_validator

from astraea.reproducibility import ReproducibilityManifest, canonical_json

IMBALANCED_ENGINES = {"engine_01_fraud", "engine_02_crime_network", "engine_03_credit_risk"}


class SplitProtocolMetadata(BaseModel):
    """Split configuration attested for a benchmark entry."""

    split_type: str = "chronological_oot"
    embargo_delta: float = 0.0
    entity_disjoint: bool = False
    out_of_time_verified: bool = True


class BenchmarkEntry(BaseModel):
    """Single immutable scientific evaluation entry recorded in the Benchmark Ledger."""

    run_id: str = Field(default_factory=lambda: f"run_{uuid.uuid4().hex[:12]}")
    recorded_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    engine_id: str
    model_name: str
    experiment_arm: str = "CUSTOM"
    dataset_id: str
    dataset_version: str
    is_synthetic: bool
    primary_metric_name: str
    primary_metric_value: float
    primary_metric_ci: tuple[float, float] | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    calibration_ece: float | None = None
    calibration_brier: float | None = None
    baseline_run_id: str | None = None
    p_value_vs_baseline: float | None = None
    split_protocol: SplitProtocolMetadata = Field(default_factory=SplitProtocolMetadata)
    leakage_check_passed: bool
    reproducibility: ReproducibilityManifest
    notes: str = ""

    @model_validator(mode="after")
    def _enforce_scientific_controls(self) -> BenchmarkEntry:
        if not self.leakage_check_passed:
            raise ValueError(
                "Refusing to log benchmark entry with leakage_check_passed=False. "
                "Fix data leakage before recording official results."
            )
        if self.engine_id in IMBALANCED_ENGINES and self.primary_metric_name.lower() == "accuracy":
            raise ValueError(
                f"Raw 'accuracy' is prohibited as the primary metric for {self.engine_id}. "
                "Use PR-AUC, Recall@K, ROC-AUC/KS, Brier, or expected cost instead."
            )
        return self


class BenchmarkLedger:
    """Local-first append-only SQLite + JSONL scientific Benchmark Ledger."""

    def __init__(self, db_path: Path, jsonl_path: Path | None = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = jsonl_path or self.db_path.with_suffix(".jsonl")
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS benchmark_runs (
                    run_id TEXT PRIMARY KEY,
                    recorded_at_utc TEXT NOT NULL,
                    engine_id TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    experiment_arm TEXT NOT NULL,
                    dataset_id TEXT NOT NULL,
                    dataset_version TEXT NOT NULL,
                    is_synthetic INTEGER NOT NULL,
                    primary_metric_name TEXT NOT NULL,
                    primary_metric_value REAL NOT NULL,
                    calibration_ece REAL,
                    calibration_brier REAL,
                    leakage_check_passed INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    git_commit TEXT,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def record(self, entry: BenchmarkEntry) -> str:
        """Append a validated BenchmarkEntry to SQLite and JSONL mirror."""
        payload = entry.model_dump(mode="json")
        serialized = canonical_json(payload)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO benchmark_runs (
                    run_id, recorded_at_utc, engine_id, model_name, experiment_arm,
                    dataset_id, dataset_version, is_synthetic, primary_metric_name,
                    primary_metric_value, calibration_ece, calibration_brier,
                    leakage_check_passed, config_hash, git_commit, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.run_id,
                    entry.recorded_at_utc.astimezone(timezone.utc).isoformat(),
                    entry.engine_id,
                    entry.model_name,
                    entry.experiment_arm,
                    entry.dataset_id,
                    entry.dataset_version,
                    int(entry.is_synthetic),
                    entry.primary_metric_name,
                    entry.primary_metric_value,
                    entry.calibration_ece,
                    entry.calibration_brier,
                    int(entry.leakage_check_passed),
                    entry.reproducibility.config_hash,
                    entry.reproducibility.git_commit,
                    serialized,
                ),
            )
            conn.commit()

        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(serialized + "\n")

        return entry.run_id

    def get(self, run_id: str) -> BenchmarkEntry | None:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT payload_json FROM benchmark_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return BenchmarkEntry.model_validate(json.loads(row[0]))

    def query(
        self,
        engine_id: str | None = None,
        dataset_id: str | None = None,
        experiment_arm: str | None = None,
    ) -> list[BenchmarkEntry]:
        clauses: list[str] = []
        params: list[Any] = []
        if engine_id is not None:
            clauses.append("engine_id = ?")
            params.append(engine_id)
        if dataset_id is not None:
            clauses.append("dataset_id = ?")
            params.append(dataset_id)
        if experiment_arm is not None:
            clauses.append("experiment_arm = ?")
            params.append(experiment_arm)

        sql = "SELECT payload_json FROM benchmark_runs"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY recorded_at_utc ASC"

        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [BenchmarkEntry.model_validate(json.loads(r[0])) for r in rows]

    def count(self) -> int:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT COUNT(*) FROM benchmark_runs").fetchone()
        return int(row[0]) if row else 0
