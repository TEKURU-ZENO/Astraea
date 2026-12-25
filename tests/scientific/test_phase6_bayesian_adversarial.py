"""Scientific tests for Phase 6 — Engine 07 Bayesian AI & Engine 06 Adversarial AI."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from astraea.interfaces import DecisionRecommendation
from models.adversarial.drift_and_ood import (
    ConceptDriftMonitor,
    MahalanobisOODDetector,
    population_stability_index,
)
from models.adversarial.engine import AdversarialResilienceEngine
from models.adversarial.robust_learning import CVaRDROClassifier, DataPoisoningDetector
from models.adversarial.simulator import AdversarialFinancialSimulator, EvasionResilienceTester
from models.bayesian.conformal import AdaptiveConformalInference, SplitConformalBinaryClassifier
from models.bayesian.engine import BayesianDecisionIntelligenceEngine
from models.bayesian.models import GaussianProcessRiskModel
from models.bayesian.selective import compute_risk_coverage, route_selective_decision


@pytest.mark.scientific
def test_engine07_bayesian_conformal_aci_and_selective_abstention() -> None:
    rng = np.random.default_rng(42)
    n = 1000
    X = rng.normal(0.0, 1.0, size=(n, 6))
    logit = -0.3 + 1.5 * X[:, 0] - 1.2 * X[:, 1] + 0.7 * X[:, 2]
    y = (rng.random(n) < (1.0 / (1.0 + np.exp(-logit)))).astype(np.int64)

    eng = BayesianDecisionIntelligenceEngine(alpha=0.10, seed=42)
    eng.fit(X[:600], y[:600], X[600:800], y[600:800])
    conf_rep, rc_rep = eng.evaluate_selective(X[800:], y[800:])

    # Finite-sample conformal coverage close to 90% target
    assert 0.84 <= conf_rep.empirical_coverage <= 0.98
    # Selective abstention must strictly reduce error rate at 80% coverage vs 100% coverage
    assert rc_rep.risk_at_80pct_coverage < rc_rep.full_coverage_risk
    assert rc_rep.selective_risk_reduction_at_80pct > 0.10

    # Adaptive Conformal Inference maintains ~90% coverage under abrupt stream shift
    y_stream = np.concatenate([y[800:900], 1 - y[900:]])
    out_stream = eng.predict_with_uncertainty(X[800:])["mean_prob"]
    aci_rep, alpha_traj = AdaptiveConformalInference(alpha_target=0.10, gamma=0.05).run_online(
        y[600:800], eng.predict_with_uncertainty(X[600:800])["mean_prob"], y_stream, out_stream
    )
    assert 0.80 <= aci_rep.empirical_coverage <= 0.98
    assert len(alpha_traj) == len(y_stream)

    # Gaussian Process epistemic std increases far outside training support
    gp = GaussianProcessRiskModel(max_train_points=200, seed=42).fit(X[:200], y[:200].astype(np.float64))
    _, std_id = gp.predict_with_std(X[200:220])
    _, std_ood = gp.predict_with_std(X[200:220] + 6.0)
    assert float(np.mean(std_ood)) > float(np.mean(std_id))

    # Selective 5-way routing table checks
    rec_shift, abst_s, _ = route_selective_decision(0.8, 0.05, 1, ood_shift_flag=True)
    assert rec_shift == DecisionRecommendation.FLAG_DISTRIBUTION_SHIFT and abst_s is True
    rec_amb, abst_a, _ = route_selective_decision(0.55, 0.05, 2, ood_shift_flag=False)
    assert rec_amb == DecisionRecommendation.HUMAN_REVIEW_REQUIRED and abst_a is False
    rec_hi, _, _ = route_selective_decision(0.85, 0.03, 1, ood_shift_flag=False)
    assert rec_hi == DecisionRecommendation.PRIORITIZE_INVESTIGATION

    assessment = eng.assess("acct_99", datetime.now(timezone.utc), {"x_row": X[801], "ood_shift_flag": False})
    assert assessment.engine_id == "engine_07_bayesian"
    assert assessment.requires_human_review is True


@pytest.mark.scientific
def test_engine06_drift_ood_dro_poisoning_evasion_and_simulator() -> None:
    rng = np.random.default_rng(7)
    X_id = rng.normal(0.0, 1.0, size=(600, 8))
    X_shifted = rng.normal(1.8, 1.2, size=(300, 8))

    # PSI & Concept Drift Monitor
    assert population_stability_index(X_id[:, 0], X_id[:300, 0]) < 0.15
    assert population_stability_index(X_id[:, 0], X_shifted[:, 0]) > 0.25

    mon = ConceptDriftMonitor()
    drift_rep = mon.compare_distributions(X_id, X_shifted)
    assert drift_rep.drift_severity == "severe_shift"
    assert drift_rep.drifted_feature_count >= 6

    # Page-Hinkley catches abrupt error increase after index 100
    err_stream = np.concatenate([rng.uniform(0.05, 0.12, 100), rng.uniform(0.45, 0.65, 120)])
    ph = mon.page_hinkley_detect(err_stream, delta=0.01, threshold=10.0)
    assert ph.drift_detected is True
    assert ph.first_alarm_index is not None and ph.first_alarm_index >= 100

    # Mahalanobis OOD detector separates OOD cluster with high AUROC
    ood = MahalanobisOODDetector().fit(X_id[:400])
    assert ood.evaluate_ood_auroc(X_id[400:], X_shifted) > 0.92

    # CVaR-DRO + Evasion Tester + Poisoning Scanner
    y_id = (rng.random(600) < (1.0 / (1.0 + np.exp(-(2.0 * X_id[:, 0] - 1.5 * X_id[:, 1]))))).astype(np.int64)
    dro = CVaRDROClassifier(alpha_cvar=0.40, epochs=22, seed=7).fit(X_id[:450], y_id[:450])
    ev_rep = EvasionResilienceTester().evaluate(dro, X_id[450:], y_id[450:], epsilon_std=0.25)
    assert ev_rep.clean_pr_auc > 0.80

    # Poisoning scanner catches injected high-confidence label flips
    y_poisoned = y_id.copy()
    confident_idx = np.where(np.abs(2.0 * X_id[:, 0] - 1.5 * X_id[:, 1]) > 2.5)[0][:18]
    y_poisoned[confident_idx] = 1 - y_poisoned[confident_idx]
    p_rep, _ = DataPoisoningDetector(contamination=0.06, seed=7).scan(X_id, y_poisoned)
    caught = len(set(confident_idx.tolist()) & set(p_rep.flagged_indices))
    assert caught / max(1, len(confident_idx)) >= 0.60

    # Multi-Agent Adversarial Simulator: adaptive defender strongly beats static post-shift
    sim = AdversarialFinancialSimulator(seed=42).run(n_rounds=10, shift_round=4)
    assert sim.adaptive_mean_pr_auc_post_shift > sim.static_mean_pr_auc_post_shift + 0.15

    # Governed Engine 06 assessment flags OOD input
    eng6 = AdversarialResilienceEngine(seed=7).fit(X_id[:450], y_id[:450])
    ood_assess = eng6.assess("ent_ood", datetime.now(timezone.utc), {"x_row": np.full(8, 7.0)})
    assert ood_assess.engine_id == "engine_06_adversarial"
    assert ood_assess.uncertainty.distribution_shift_flag is True
    assert ood_assess.recommendation == DecisionRecommendation.FLAG_DISTRIBUTION_SHIFT
