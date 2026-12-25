"""Core typed contracts and swappable plane protocols across ASTRAEA's 7 planes."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Protocol, Sequence, runtime_checkable

from pydantic import BaseModel, Field


class RiskScale(str, Enum):
    """Three-scale financial intelligence hierarchy."""

    MICRO = "micro"
    MESO = "meso"
    MACRO = "macro"


class AccessClassification(str, Enum):
    """Data sensitivity classification for privacy and governance controls."""

    PUBLIC = "public"
    SYNTHETIC = "synthetic"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED_PII = "restricted_pii"


class DecisionRecommendation(str, Enum):
    """Explicit separation between model prediction and governed operational recommendation."""

    MONITOR = "monitor"
    PRIORITIZE_INVESTIGATION = "prioritize_investigation"
    HUMAN_REVIEW_REQUIRED = "human_review_required"
    FLAG_DISTRIBUTION_SHIFT = "flag_distribution_shift"
    ABSTAIN_INSUFFICIENT_EVIDENCE = "abstain_insufficient_evidence"


class ProvenanceMetadata(BaseModel):
    """Mandatory lineage and temporal provenance attached to every canonical record."""

    record_id: str
    event_timestamp: datetime
    ingestion_timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    source_system: str
    schema_version: str = "1.0.0"
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    lineage_id: str
    access_classification: AccessClassification = AccessClassification.SYNTHETIC


class UncertaintyEstimate(BaseModel):
    """Structured predictive uncertainty decomposing epistemic and aleatoric components."""

    epistemic: float = Field(..., ge=0.0)
    aleatoric: float = Field(..., ge=0.0)
    total: float = Field(..., ge=0.0)
    confidence_interval: tuple[float, float] | None = None
    conformal_coverage_level: float | None = Field(default=None, gt=0.0, lt=1.0)
    distribution_shift_flag: bool = False
    abstained: bool = False
    abstention_reason: str | None = None


class EngineAssessment(BaseModel):
    """Standard non-collapsing output emitted by an ASTRAEA intelligence engine."""

    engine_id: str
    scale: RiskScale
    entity_id: str
    as_of: datetime
    point_estimate: float
    metric_name: str
    uncertainty: UncertaintyEstimate
    recommendation: DecisionRecommendation = DecisionRecommendation.HUMAN_REVIEW_REQUIRED
    evidence: dict[str, Any] = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list)
    requires_human_review: bool = True
    governance_notice: str = (
        "Investigative risk indicator only; does not establish guilt or authorize unreviewable action."
    )


@runtime_checkable
class DataRepository(Protocol):
    """P1 Data Plane storage contract (local SQLite/DuckDB/Parquet -> Postgres/ClickHouse)."""

    def write_records(self, table: str, records: Sequence[dict[str, Any]]) -> int: ...

    def query_as_of(
        self,
        table: str,
        as_of: datetime,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]: ...


@runtime_checkable
class EventStream(Protocol):
    """P1/P2 streaming event bus contract (local in-memory/WAL -> Kafka/Flink)."""

    def publish(self, topic: str, event: dict[str, Any]) -> None: ...

    def consume(self, topic: str, max_items: int = 100) -> list[dict[str, Any]]: ...


@runtime_checkable
class GraphStore(Protocol):
    """P2 Knowledge Plane temporal graph contract (NetworkX/PyG -> distributed graph DB)."""

    def add_entity(self, entity_id: str, node_type: str, attributes: dict[str, Any]) -> None: ...

    def add_interaction(
        self,
        source_id: str,
        target_id: str,
        edge_type: str,
        event_timestamp: datetime,
        attributes: dict[str, Any],
    ) -> None: ...

    def neighborhood_as_of(
        self,
        entity_id: str,
        as_of: datetime,
        hops: int = 1,
    ) -> dict[str, Any]: ...


@runtime_checkable
class IntelligenceEngine(Protocol):
    """P4 Intelligence Plane common engine contract."""

    engine_id: str
    scale: RiskScale

    def assess(
        self,
        entity_id: str,
        as_of: datetime,
        context: dict[str, Any],
    ) -> EngineAssessment: ...
