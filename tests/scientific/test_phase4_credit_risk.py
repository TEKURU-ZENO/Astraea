"""Scientific tests for Phase 4 — Engine 03 Quantitative Credit Risk Intelligence."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from models.credit_risk.engine import CreditRiskIntelligenceEngine
from models.credit_risk.lgd_ead_ecl import EADModel, HurdleLGDModel, IFRS9ECLCalculator
from models.credit_risk.metrics import (
    concordance_index,
    gini_stability_metric,
    ks_statistic,
    regression_error_metrics,
    time_dependent_brier_score,
)
from models.credit_risk.migration import CreditMigrationMatrix
from models.credit_risk.pd_models import PitTtcConverter
from models.credit_risk.survival import (
    CompetingRisksSurvivalModel,
    CoxPHSurvivalModel,
    DeepSurvivalModel,
)


def _make_credit_cohort(n: int = 800, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(n, 6))
    logit = -1.4 + 1.1 * X[:, 0] - 0.8 * X[:, 1] + 0.6 * X[:, 2] ** 2
    probs = 1.0 / (1.0 + np.exp(-logit))
    y = (rng.random(n) < probs).astype(np.int64)

    # Survival durations & competing events (1=default, 2=prepay, 0=censored)
    rate_def = np.exp(-2.2 + 0.8 * X[:, 0] - 0.5 * X[:, 1])
    rate_pre = np.exp(-2.4 - 0.4 * X[:, 0] + 0.5 * X[:, 3])
    t_def = rng.exponential(1.0 / rate_def)
    t_pre = rng.exponential(1.0 / rate_pre)
    censor_t = np.full(n, 6.0)
    durations = np.minimum(np.minimum(t_def, t_pre), censor_t)
    events = np.zeros(n, dtype=np.int64)
    events[(t_def <= t_pre) & (t_def < censor_t)] = 1
    events[(t_pre < t_def) & (t_pre < censor_t)] = 2
    return X, y, np.maximum(0.1, durations), events


@pytest.mark.scientific
def test_pd_models_pit_ttc_and_nam_explanations() -> None:
    X, y, _, _ = _make_credit_cohort(n=900, seed=7)
    X_tr, y_tr = X[:550], y[:550]
    X_va, y_va = X[550:700], y[550:700]
    X_te, y_te = X[700:], y[700:]

    engine = CreditRiskIntelligenceEngine(asset_correlation=0.15, seed=7)
    engine.fit(X_tr, y_tr, X_val=X_va, y_val=y_va)
    reports = engine.evaluate_all_pd_models(X_te, y_te, n_bootstrap=80)

    assert reports["engine_03_pd_ensemble"].roc_auc > 0.78
    assert reports["credit_neural_additive_model"].roc_auc > 0.75
    assert reports["credit_probit"].roc_auc > 0.72
    assert reports["engine_03_pd_ensemble"].ks_stat > 0.40

    # PIT/TTC invertibility and monotonic stress direction
    conv = PitTtcConverter(asset_correlation=0.15)
    pd_ttc = np.array([0.02, 0.08, 0.20])
    pd_stress = conv.ttc_to_pit(pd_ttc, macro_z=-2.0)
    pd_boom = conv.ttc_to_pit(pd_ttc, macro_z=+1.5)
    assert np.all(pd_stress > pd_ttc)
    assert np.all(pd_boom < pd_ttc)
    assert np.allclose(conv.pit_to_ttc(pd_stress, macro_z=-2.0), pd_ttc, atol=1e-6)

    # Governed assessment + early warning
    assessment = engine.assess(
        entity_id="borrower_001",
        as_of=datetime.now(timezone.utc),
        context={"x_row": X_te[0], "macro_z": -1.5, "lgd": 0.5, "ead": 25_000.0, "days_past_due": 45},
    )
    assert assessment.engine_id == "engine_03_credit_risk"
    assert assessment.evidence["ifrs9_ecl"]["ifrs9_stage"] == 2
    assert assessment.requires_human_review is True

    ew = engine.evaluate_early_warning([0, 1, 2], [0.35, 0.55, 0.78], macro_stress_z=-1.4, distressed_counterparties=2)
    assert ew.deterioration_score >= 0.75
    assert len(ew.flags) >= 4


@pytest.mark.scientific
def test_lgd_ead_ifrs9_ecl_and_basel_capital_separation() -> None:
    rng = np.random.default_rng(12)
    X = rng.normal(0, 1, size=(200, 4))
    lgd_obs = np.clip(0.55 + 0.12 * X[:, 0] + rng.normal(0, 0.08, 200), 0.0, 1.0)
    lgd_obs[:30] = 0.0  # full cures

    lgd_mod = HurdleLGDModel(seed=12).fit(X[:150], lgd_obs[:150])
    pred_lgd, p_rec = lgd_mod.predict(X[150:], collateral_ratio=np.full(50, 0.4), collateral_haircut=0.25)
    assert np.all((pred_lgd >= 0.0) & (pred_lgd <= 1.0))
    assert np.all((p_rec >= 0.0) & (p_rec <= 1.0))
    assert regression_error_metrics(lgd_obs[150:], pred_lgd)["mae"] < 0.25

    ead_mod = EADModel().fit(X[:150], np.clip(0.45 + 0.1 * X[:150, 1], 0.0, 1.0))
    ead, ccf = ead_mod.predict_ead(X[150:], drawn_balance=np.full(50, 4000.0), credit_limit=np.full(50, 10_000.0))
    assert np.all(ead >= 4000.0)
    assert np.all((ccf >= 0.0) & (ccf <= 1.25))

    calc = IFRS9ECLCalculator()
    st1 = calc.compute_ecl(pd_pit_annual=0.02, pd_origination=0.02, lgd=0.45, ead=100_000.0, remaining_years=4, days_past_due=0)
    st2 = calc.compute_ecl(pd_pit_annual=0.08, pd_origination=0.02, lgd=0.45, ead=100_000.0, remaining_years=4, days_past_due=0)
    st3 = calc.compute_ecl(pd_pit_annual=0.50, pd_origination=0.02, lgd=0.45, ead=100_000.0, remaining_years=4, days_past_due=95)
    assert st1.ifrs9_stage == 1 and st1.reported_ifrs9_ecl == st1.ecl_12m
    assert st2.ifrs9_stage == 2 and st2.reported_ifrs9_ecl == st2.ecl_lifetime
    assert st2.reported_ifrs9_ecl > st1.reported_ifrs9_ecl
    assert st3.ifrs9_stage == 3
    assert st1.basel_irb_regulatory_capital > 0.0


@pytest.mark.scientific
def test_survival_competing_risks_and_credit_migration() -> None:
    X, _, durations, events = _make_credit_cohort(n=700, seed=21)
    X_tr, d_tr, e_tr = X[:500], durations[:500], events[:500]
    X_te, d_te, e_te = X[500:], durations[500:], events[500:]
    e_bin_tr = (e_tr == 1).astype(np.int64)
    e_bin_te = (e_te == 1).astype(np.int64)

    cox = CoxPHSurvivalModel(alpha_l2=0.05).fit(X_tr, d_tr, e_bin_tr)
    ds = DeepSurvivalModel(hidden_dim=24, epochs=30, seed=21).fit(X_tr, d_tr, e_bin_tr)
    cr = CompetingRisksSurvivalModel(alpha_l2=0.05).fit(X_tr, d_tr, e_tr)

    c_cox = concordance_index(d_te, e_bin_te, cox.predict_log_hazard(X_te))
    c_ds = concordance_index(d_te, e_bin_te, ds.predict_log_hazard(X_te))
    assert c_cox > 0.65
    assert c_ds > 0.65

    td_brier = time_dependent_brier_score(d_te, e_bin_te, cox.predict_survival_prob(X_te, 4.0), eval_time=4.0)
    assert 0.0 <= td_brier <= 0.35

    # Competing risks CIF(Default) must never exceed naive single-cause 1 - S_1(t)
    cif = cr.predict_default_cif(X_te, horizon=4.0)
    naive_pd = cox.predict_cumulative_pd(X_te, horizon=4.0)
    assert np.all(cif <= naive_pd + 1e-6)

    # Credit migration matrix properties & macro recession shift
    rng = np.random.default_rng(21)
    panel = np.zeros((300, 6), dtype=np.int64)
    for t in range(1, 6):
        step = rng.choice([0, 0, 0, 1], size=300)
        panel[:, t] = np.minimum(3, panel[:, t - 1] + step)
    mig = CreditMigrationMatrix.fit_from_panel(panel, states=["Current", "1M", "2M", "Default"])
    assert np.allclose(mig.matrix.sum(axis=1), 1.0)
    assert mig.matrix[-1, -1] == 1.0
    stressed = mig.stress_shift(macro_z=-2.0)
    assert stressed.matrix[0, -1] > mig.matrix[0, -1]
    assert np.allclose(mig.multi_horizon(3).sum(axis=1), 1.0)

    # Gini stability metric sanity check
    stab = gini_stability_metric(np.repeat(np.arange(5), 40), e_bin_te, 1.0 - cox.predict_survival_prob(X_te, 4.0))
    assert "stability_score" in stab
