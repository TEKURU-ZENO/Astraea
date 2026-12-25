"""Unified P1 Ingestion Pipeline combining validation, storage, lineage, streaming, and audit."""

from __future__ import annotations

from typing import Any, Sequence

from pydantic import BaseModel

from astraea.interfaces import DataRepository, EventStream
from data.contracts.entities import CanonicalRecord
from data.provenance.lineage import LineageRecord, LineageTracker
from data.validation.quality import DataQualityEngine, QualityReport
from governance.audit.ledger import AuditLedger


class IngestionResult(BaseModel):
    table_name: str
    written_count: int
    quality_report: QualityReport
    lineage: LineageRecord


class IngestionPipeline:
    """Validates, stores, tracks lineage, publishes stream events, and audits canonical data."""

    def __init__(
        self,
        repository: DataRepository,
        lineage_tracker: LineageTracker,
        quality_engine: DataQualityEngine | None = None,
        event_stream: EventStream | None = None,
        audit_ledger: AuditLedger | None = None,
    ) -> None:
        self.repository = repository
        self.lineage = lineage_tracker
        self.quality = quality_engine or DataQualityEngine(max_error_rate=0.0)
        self.stream = event_stream
        self.audit = audit_ledger

    def ingest(
        self,
        table_name: str,
        dataset_id: str,
        records: Sequence[dict[str, Any] | CanonicalRecord],
        known_account_ids: set[str] | None = None,
        parent_lineage_ids: list[str] | None = None,
        actor: str = "ingestion_pipeline",
        strict: bool = True,
    ) -> IngestionResult:
        valid_models, report = self.quality.validate_batch(
            table_name=table_name,
            records=records,
            known_account_ids=known_account_ids,
        )
        if strict and not report.passed:
            raise ValueError(
                f"Ingestion blocked by DataQualityEngine for '{table_name}': "
                f"{report.invalid_records} invalid, {report.duplicate_record_ids} duplicates, "
                f"{report.referential_violations} referential violations."
            )

        serialized = [m.model_dump(mode="json") for m in valid_models]
        written = self.repository.write_records(table_name, serialized) if serialized else 0
        content_hash = LineageTracker.hash_records(serialized)

        lineage_rec = self.lineage.register(
            dataset_id=dataset_id,
            stage="canonical_ingested",
            transform_name=f"ingest_{table_name}",
            record_count=written,
            content_hash=content_hash,
            parent_lineage_ids=parent_lineage_ids or [],
            metadata={"table_name": table_name, "quality_passed": report.passed},
        )

        if self.stream is not None:
            topic = f"canonical.{table_name}"
            for rec in serialized:
                self.stream.publish(topic, rec)

        if self.audit is not None:
            self.audit.append(
                actor=actor,
                action="data.ingest",
                resource_type="table",
                resource_id=f"{dataset_id}:{table_name}",
                details={
                    "written_count": written,
                    "lineage_id": lineage_rec.lineage_id,
                    "content_hash": content_hash,
                    "quality_passed": report.passed,
                },
            )

        return IngestionResult(
            table_name=table_name,
            written_count=written,
            quality_report=report,
            lineage=lineage_rec,
        )
