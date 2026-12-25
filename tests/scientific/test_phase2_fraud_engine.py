"""Scientific tests for Phase 2 — Engine 01 Financial Fraud Intelligence."""

from __future__ import annotations

import numpy as np
import pytest

from data.ingestion.feature_store import PointInTimeFeatureStore
from data.synthetic_generation.world_generator import generate_synthetic_financial_world
from models.fraud.engine import FraudIntelligenceEngine
from research.benchmarks.splits import chronological_split


@pytest.mark.scientific
def test_phase2_fraud_engine_chronological_oot_performance() -> None:
    world = generate_synthetic_financial_world(
        seed=42,
        n_customers=100,
        n_merchants=16,
        n_days=30,
        n_fraud_rings=4,
        ring_size=4,
    )
    fm = PointInTimeFeatureStore().build_transaction_features(world.transactions)
    split = chronological_split(fm.timestamps, train_ratio=0.55, val_ratio=0.20, embargo_delta=3600.0)
    assert split.leakage_report.passed is True

    engine = FraudIntelligenceEngine(seq_len=6, seed=42)
    engine.fit(fm, split.train_idx, split.val_idx, fp_investigation_cost=25.0)
    reports = engine.evaluate_all_models(fm, split.test_idx, k_alerts=40, n_bootstrap=100)

    ens = reports["engine_01_ensemble"]
    xgb = reports["xgboost_fraud"]
    iso = reports["isolation_zeroday"]
    vae = reports["vae_zeroday"]

    # Strong supervised & ensemble discrimination on strict OOT holdout
    assert ens.pr_auc > 0.70
    assert xgb.pr_auc > 0.70
    assert ens.roc_auc > 0.85
    assert ens.cost_savings_ratio > 0.50
    assert 0.0 <= ens.calibration.ece <= 0.30

    # Zero-day unsupervised detectors trained only on normal traffic still rank anomalies above random
    base_fraud_rate = float(np.mean(fm.y[split.test_idx] == 1))
    assert iso.pr_auc > base_fraud_rate * 2.0
    assert vae.pr_auc > base_fraud_rate * 2.0

    # Governed EngineAssessment on a known fraudulent test transaction
    fraud_test_rows = split.test_idx[fm.y[split.test_idx] == 1]
    assert len(fraud_test_rows) > 0
    assessment = engine.assess_transaction(fm, int(fraud_test_rows[0]))
    assert assessment.engine_id == "engine_01_fraud"
    assert assessment.requires_human_review is True
    assert "top_feature_z_deviations" in assessment.evidence
    assert assessment.uncertainty.total >= assessment.uncertainty.epistemic
