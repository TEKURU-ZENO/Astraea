"""Scientific tests for Phase 7 — Engine 11 ASTRAEA Financial Foundation Model (AFFM)."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from models.foundation_model.encoders import hash_financial_texts
from models.foundation_model.engine import ASTRAEAFoundationModelEngine
from models.foundation_model.evaluation import audit_negative_transfer


@pytest.mark.scientific
def test_affm_multimodal_ssl_pcgrad_and_missing_modality_graceful_handling() -> None:
    rng = np.random.default_rng(42)
    n = 400
    X_tab = rng.normal(0.0, 1.0, size=(n, 8))
    X_seq = rng.normal(0.0, 1.0, size=(n, 5, 3))
    X_seq[:, -1, 0] += 0.8 * X_tab[:, 0]
    texts = [f"acct sector_{i % 3} {'high_debt' if X_tab[i, 0] > 0.5 else 'low_debt'}" for i in range(n)]
    X_doc = hash_financial_texts(texts, dim=16).numpy()

    y_bin = (rng.random(n) < (1.0 / (1.0 + np.exp(-(1.6 * X_tab[:, 0] + 1.2 * X_seq[:, -1, 0] - 0.8 * X_tab[:, 1]))))).astype(
        np.int64
    )
    y_reg = 0.7 * X_tab[:, 0] - 0.5 * X_tab[:, 2] + rng.normal(0, 0.2, n)

    eng = ASTRAEAFoundationModelEngine(tab_dim=8, seq_dim=3, doc_dim=16, d_model=32, seed=42)
    stats = eng.pretrain(X_tab[:300], X_seq[:300], X_doc[:300], epochs=10)
    assert stats.final_loss < stats.initial_loss

    # Multi-task fine-tuning with PCGrad conflict projection
    ft_losses = eng.finetune(
        X_tab[:300],
        {"credit_default": (y_bin[:300], "binary"), "risk_forecast": (y_reg[:300], "regression")},
        X_seq=X_seq[:300],
        X_doc=X_doc[:300],
        epochs=14,
        use_pcgrad=True,
    )
    assert "credit_default" in ft_losses and "risk_forecast" in ft_losses

    # Full-modality inference
    probs, unc = eng.predict_task("credit_default", X_tab[300:], X_seq[300:], X_doc[300:], kind="binary")
    assert probs.shape == (100,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.all(unc > 0.0)

    # Missing-modality inference (tabular only — seq & doc omitted cleanly!)
    probs_tab_only, _ = eng.predict_task("credit_default", X_tab[300:], X_seq=None, X_doc=None, kind="binary")
    assert probs_tab_only.shape == (100,)
    assert np.all(np.isfinite(probs_tab_only))

    # Shared representation encoding
    z, z_unc = eng.encode(X_tab[300:], X_seq[300:], X_doc[300:])
    assert z.shape == (100, 32)
    assert z_unc.shape == (100,)

    # Governed EngineAssessment
    assessment = eng.assess(
        entity_id="ent_affm_01",
        as_of=datetime.now(timezone.utc),
        context={"task_name": "credit_default", "x_tab": X_tab[301], "x_seq": X_seq[301], "x_doc": X_doc[301]},
    )
    assert assessment.engine_id == "engine_11_affm"
    assert assessment.requires_human_review is True
    assert len(assessment.evidence["modalities_active"]) == 3


@pytest.mark.scientific
def test_negative_transfer_audit_detects_degradation_and_gains() -> None:
    audit_pos = audit_negative_transfer(
        single_scores={"credit_auc": 0.75, "forecast_mae": 0.25},
        joint_scores={"credit_auc": 0.77, "forecast_mae": 0.22},
        higher_is_better={"credit_auc": True, "forecast_mae": False},
    )
    assert audit_pos.negative_transfer_detected is False
    assert audit_pos.transfer_deltas["credit_auc"] > 0.0
    assert audit_pos.transfer_deltas["forecast_mae"] > 0.0

    audit_neg = audit_negative_transfer(
        single_scores={"credit_auc": 0.78, "forecast_mae": 0.20},
        joint_scores={"credit_auc": 0.73, "forecast_mae": 0.21},
        higher_is_better={"credit_auc": True, "forecast_mae": False},
        tolerance=0.005,
    )
    assert audit_neg.negative_transfer_detected is True
    assert audit_neg.transfer_deltas["credit_auc"] < 0.0
