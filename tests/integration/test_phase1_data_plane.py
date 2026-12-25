"""Integration tests for Phase 1 Financial Data Intelligence Plane."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from astraea.interfaces import ProvenanceMetadata
from data.contracts.entities import Customer, Transaction
from data.entity_resolution.resolver import ProbabilisticEntityResolver
from data.ingestion.feature_store import PointInTimeFeatureStore
from data.ingestion.pipeline import IngestionPipeline
from data.provenance.lineage import LineageTracker
from data.synthetic_generation.world_generator import generate_synthetic_financial_world
from data.validation.quality import DataQualityEngine
from governance.audit.ledger import AuditLedger
from infrastructure.storage.local_store import LocalSQLiteRepository
from infrastructure.streaming.local_bus import InMemoryEventStream


@pytest.mark.integration
def test_phase1_validation_lineage_pit_storage_and_stream(tmp_path: Path) -> None:
    world = generate_synthetic_financial_world(seed=7, n_customers=40, n_merchants=8, n_days=12, n_fraud_rings=2, ring_size=3)
    repo = LocalSQLiteRepository(tmp_path / "store.sqlite")
    lineage = LineageTracker(tmp_path / "lineage.sqlite")
    stream = InMemoryEventStream()
    audit = AuditLedger(tmp_path / "audit.sqlite")
    pipeline = IngestionPipeline(repo, lineage, event_stream=stream, audit_ledger=audit)

    acct_ids = {a.account_id for a in world.accounts}
    res_accts = pipeline.ingest("accounts", world.dataset_id, world.accounts)
    res_txs = pipeline.ingest(
        "transactions",
        world.dataset_id,
        world.transactions,
        known_account_ids=acct_ids,
        parent_lineage_ids=[res_accts.lineage.lineage_id],
    )

    assert res_accts.quality_report.passed is True
    assert res_txs.quality_report.passed is True
    assert res_txs.written_count == len(world.transactions)
    assert stream.pending_count("canonical.transactions") == len(world.transactions)

    # Lineage ancestry connects transactions -> accounts
    ancestors = lineage.ancestors(res_txs.lineage.lineage_id)
    assert len(ancestors) == 2

    # Strict point-in-time query returns ONLY records with event_timestamp <= midpoint
    mid_ts = world.transactions[len(world.transactions) // 2].provenance.event_timestamp
    pit_rows = repo.query_as_of("transactions", as_of=mid_ts)
    assert len(pit_rows) > 0
    assert len(pit_rows) < len(world.transactions)
    assert all(
        datetime.fromisoformat(r["provenance"]["event_timestamp"].replace("Z", "+00:00")) <= mid_ts
        for r in pit_rows
    )

    ok, errors = audit.verify_chain()
    assert ok is True
    assert errors == []


@pytest.mark.integration
def test_data_quality_engine_catches_bad_records_and_duplicates() -> None:
    now = datetime.now(timezone.utc)
    prov1 = ProvenanceMetadata(record_id="r1", event_timestamp=now, source_system="test", lineage_id="l1")
    valid_tx = Transaction(
        transaction_id="tx1",
        source_account_id="a1",
        target_account_id="a2",
        source_entity_id="e1",
        target_entity_id="e2",
        amount=100.0,
        provenance=prov1,
    )
    # Duplicate record_id + invalid negative amount + orphan account
    bad_records = [
        valid_tx.model_dump(),
        valid_tx.model_dump(),  # duplicate record_id
        {**valid_tx.model_dump(), "amount": -50.0, "provenance": {**prov1.model_dump(), "record_id": "r2"}},
        {
            **valid_tx.model_dump(),
            "target_account_id": "unknown_acct",
            "provenance": {**prov1.model_dump(), "record_id": "r3"},
        },
    ]

    qe = DataQualityEngine(max_error_rate=0.0)
    valid, report = qe.validate_batch("transactions", bad_records, known_account_ids={"a1", "a2"})
    assert report.passed is False
    assert len(valid) == 1
    assert report.duplicate_record_ids == 1
    assert report.referential_violations == 1
    assert report.invalid_records == 3


@pytest.mark.integration
def test_probabilistic_entity_resolution_clusters_linked_identities() -> None:
    now = datetime.now(timezone.utc)
    def _c(cid: str, name: str, email: str, dev: str) -> Customer:
        return Customer(
            customer_id=cid,
            entity_id=f"e_{cid}",
            full_name=name,
            email_hash=email,
            device_ids=[dev],
            provenance=ProvenanceMetadata(record_id=f"rec_{cid}", event_timestamp=now, source_system="test", lineage_id="l1"),
        )

    customers = [
        _c("c1", "Aarav Sharma", "h_email_1", "dev_shared"),
        _c("c2", "Aarav  Sharma", "h_email_1", "dev_other"),
        _c("c3", "Priya Nair", "h_email_2", "dev_unique"),
    ]
    clusters = ProbabilisticEntityResolver(match_threshold=0.65).resolve(customers)
    assert len(clusters) == 2
    sizes = sorted(len(c.member_customer_ids) for c in clusters)
    assert sizes == [1, 2]


@pytest.mark.integration
def test_synthetic_world_determinism_and_pit_feature_store() -> None:
    w1 = generate_synthetic_financial_world(seed=99, n_customers=40, n_merchants=8, n_days=14)
    w2 = generate_synthetic_financial_world(seed=99, n_customers=40, n_merchants=8, n_days=14)
    assert len(w1.transactions) == len(w2.transactions)
    assert [t.amount for t in w1.transactions[:20]] == [t.amount for t in w2.transactions[:20]]

    fm = PointInTimeFeatureStore().build_transaction_features(w1.transactions)
    assert fm.X.shape == (len(w1.transactions), len(fm.feature_names))
    assert np.all(np.isfinite(fm.X))
    assert np.all(fm.feature_timestamps <= fm.timestamps)
    assert int(np.sum(fm.y == 1)) > 0
