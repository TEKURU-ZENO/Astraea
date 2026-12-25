"""Scientific tests for the append-only Benchmark Ledger and metric/leakage guardrails."""

from __future__ import annotations

from pathlib import Path

import pytest

from astraea.reproducibility import capture_reproducibility_manifest
from research.benchmarks.ledger import BenchmarkEntry, BenchmarkLedger, SplitProtocolMetadata


@pytest.mark.scientific
def test_benchmark_ledger_records_and_queries(tmp_path: Path) -> None:
    ledger = BenchmarkLedger(db_path=tmp_path / "bench.sqlite")
    manifest = capture_reproducibility_manifest(seed=42, config={"model": "lgbm_v1"})

    entry = BenchmarkEntry(
        engine_id="engine_01_fraud",
        model_name="lgbm_baseline",
        experiment_arm="MODEL_A",
        dataset_id="paysim",
        dataset_version="v1.0",
        is_synthetic=True,
        primary_metric_name="pr_auc",
        primary_metric_value=0.842,
        primary_metric_ci=(0.821, 0.861),
        metrics={"pr_auc": 0.842, "recall_at_100": 0.71},
        calibration_ece=0.018,
        calibration_brier=0.012,
        split_protocol=SplitProtocolMetadata(
            split_type="chronological_oot",
            embargo_delta=3600.0,
            entity_disjoint=True,
            out_of_time_verified=True,
        ),
        leakage_check_passed=True,
        reproducibility=manifest,
    )

    run_id = ledger.record(entry)
    assert ledger.count() == 1

    fetched = ledger.get(run_id)
    assert fetched is not None
    assert fetched.primary_metric_value == pytest.approx(0.842)
    assert fetched.reproducibility.config_hash == manifest.config_hash
    assert ledger.jsonl_path.exists()

    queried = ledger.query(engine_id="engine_01_fraud", experiment_arm="MODEL_A")
    assert len(queried) == 1
    assert queried[0].run_id == run_id


@pytest.mark.scientific
def test_benchmark_ledger_rejects_leakage_and_vanity_accuracy() -> None:
    manifest = capture_reproducibility_manifest(seed=42, config={"model": "bad"})

    with pytest.raises(ValueError, match="leakage_check_passed"):
        BenchmarkEntry(
            engine_id="engine_01_fraud",
            model_name="leaked_model",
            dataset_id="ecc_fraud",
            dataset_version="v1",
            is_synthetic=False,
            primary_metric_name="pr_auc",
            primary_metric_value=0.99,
            leakage_check_passed=False,
            reproducibility=manifest,
        )

    with pytest.raises(ValueError, match="accuracy"):
        BenchmarkEntry(
            engine_id="engine_01_fraud",
            model_name="vanity_model",
            dataset_id="ecc_fraud",
            dataset_version="v1",
            is_synthetic=False,
            primary_metric_name="accuracy",
            primary_metric_value=0.998,
            leakage_check_passed=True,
            reproducibility=manifest,
        )
