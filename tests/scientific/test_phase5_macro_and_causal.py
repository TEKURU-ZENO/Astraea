"""Scientific tests for Phase 5 — Engine 04 Econometrics & Engine 05 Causal Intelligence."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from models.causal.discovery import PCStyleCausalDiscovery
from models.causal.engine import CausalFinancialIntelligenceEngine
from models.causal.estimators import (
    DifferenceInDifferencesEstimator,
    DoubleMLEstimator,
    InstrumentalVariables2SLS,
)
from models.causal.scm import build_credit_deterioration_scm
from models.econometrics.engine import MacroEconometricsEngine
from models.econometrics.local_projections import LocalProjectionsEstimator
from models.econometrics.regimes_and_volatility import (
    DynamicFactorMacroModel,
    GARCHVolatilityModel,
    MarkovRegimeDetector,
    engle_granger_cointegration_test,
)
from models.econometrics.var_models import (
    BayesianVARModel,
    FrequentistVARModel,
    crps_from_ensemble,
    diebold_mariano_test,
)


@pytest.mark.scientific
def test_engine04_var_bvar_garch_cointegration_regimes_lp_and_stress() -> None:
    rng = np.random.default_rng(42)
    t_len = 140
    # Simulate coupled 3-variable macro + credit delinquency VAR(1) system
    Y = np.zeros((t_len, 3), dtype=np.float64)
    Y[0] = [4.0, 4.5, 2.5]
    A = np.array([[0.85, -0.05, 0.0], [0.08, 0.82, 0.0], [0.05, 0.25, 0.72]])
    c = np.array([0.6, 0.6, 0.1])
    for t in range(1, t_len):
        shock = rng.normal(0.0, [0.35, 0.30, 0.20])
        if 70 <= t <= 85:
            shock += np.array([-0.5, 1.1, 0.7])  # recession regime burst
        Y[t] = c + A @ Y[t - 1] + shock

    cols = ["FEDFUNDS", "UNRATE", "DRCCLACBS"]
    var = FrequentistVARModel(lags=2).fit(Y[:110], cols)
    bvar = BayesianVARModel(lags=2, seed=42).fit(Y[:110], cols)
    var_fc = var.forecast(steps=12)
    bvar_draws = bvar.forecast_draws(steps=12, n_draws=200)
    assert len(var_fc.point_forecast) == 12
    assert bvar_draws.shape == (200, 12, 3)

    crps = crps_from_ensemble(Y[110:122, 2], bvar_draws[:, :, 2])
    assert crps > 0.0
    dm = diebold_mariano_test(
        Y[110:122, 2],
        np.asarray(var_fc.point_forecast)[:, 2],
        np.median(bvar_draws[:, :, 2], axis=0),
    )
    assert "p_value" in dm

    # GARCH(1,1) & EGARCH(1,1)
    g1 = GARCHVolatilityModel("garch").fit(np.diff(Y[:, 2]))
    g2 = GARCHVolatilityModel("egarch").fit(np.diff(Y[:, 2]))
    assert g1.result is not None and 0.0 < g1.result.persistence < 1.0
    assert g2.result is not None and len(g2.result.conditional_vol) == t_len - 1

    # Cointegration detects cointegrated random walks
    rw_x = np.cumsum(rng.normal(0, 1, size=200))
    rw_y = 2.0 * rw_x + rng.normal(0, 0.5, size=200)
    coint_rep = engle_granger_cointegration_test(rw_x, rw_y, "X", "Y")
    assert coint_rep.cointegrated_at_05 is True

    # Markov Regime Detector detects distinct low vs high stress regime
    reg_series = np.concatenate([rng.normal(2.0, 0.3, 60), rng.normal(6.5, 0.5, 40), rng.normal(2.2, 0.3, 40)])
    reg = MarkovRegimeDetector(k_regimes=2).fit(reg_series, higher_is_stress=True)
    assert reg.report is not None
    assert max(reg.report.regime_means) > 5.0
    assert np.mean(reg.report.smoothed_stress_prob[65:95]) > 0.80

    # Dynamic Factor Model & Local Projections
    dfm = DynamicFactorMacroModel(k_factors=1).fit(Y, cols)
    assert dfm.factor_series is not None and len(dfm.factor_series) == t_len

    lp_res = LocalProjectionsEstimator().estimate(
        outcome=Y[:, 2], shock=np.diff(Y[:, 1], prepend=Y[0, 1]), max_horizon=4
    )
    assert len(lp_res.irf) == 5
    assert lp_res.peak_response().beta_response > 0.0

    # Full Engine 04 Macro Credit Stress Propagation
    macro_eng = MacroEconometricsEngine(lags=2, seed=42).fit(Y, cols, delinquency_series=Y[:, 2])
    stress = macro_eng.propagate_credit_stress(
        scenario_name="recession",
        borrower_ttc_pds=np.full(100, 0.05),
        borrower_lgds=np.full(100, 0.45),
        borrower_eads=np.full(100, 20_000.0),
        rate_shock_bps=250.0,
        unemployment_shock_pct=2.5,
    )
    assert stress.stressed_portfolio_pd > stress.baseline_portfolio_pd
    assert stress.ecl_uplift_ratio > 1.5
    assessment = macro_eng.assess("us_macro", datetime.now(timezone.utc), {})
    assert assessment.engine_id == "engine_04_econometrics"


@pytest.mark.scientific
def test_engine05_scm_counterfactual_dml_iv_did_and_discovery() -> None:
    scm = build_credit_deterioration_scm()
    factual = scm.sample(400, seed=42)

    # Counterfactual consistency: intervening with the exact factual treatment reproduces factual outcome
    cf_same = scm.counterfactual(factual, interventions={"macro_rate_shock": factual["macro_rate_shock"]})
    assert np.allclose(cf_same["credit_distress"], factual["credit_distress"], atol=1e-10)

    # Counterfactual higher rate shock strictly increases credit distress
    cf_hike = scm.counterfactual(factual, interventions={"macro_rate_shock": factual["macro_rate_shock"] + 2.0})
    assert float(np.mean(cf_hike["credit_distress"] - factual["credit_distress"])) > 0.3

    # Double ML recovers true structural ATE on confounded nonlinear data
    rng = np.random.default_rng(99)
    n = 1500
    X = rng.normal(0, 1, size=(n, 3))
    A = 0.7 * X[:, 0] - 0.5 * X[:, 1] ** 2 + rng.normal(0, 1.0, n)
    true_theta = 1.35
    Y = true_theta * A + 1.2 * np.sin(X[:, 0]) + 0.8 * X[:, 2] + rng.normal(0, 0.5, n)

    dml_rep = DoubleMLEstimator(n_splits=5, nuisance_learner="gbdt", seed=99).estimate(X, A, Y)
    assert abs(dml_rep.estimate - true_theta) < 0.12
    assert dml_rep.ci_lower_95 <= true_theta <= dml_rep.ci_upper_95
    assert dml_rep.refutation_passed is True
    assert dml_rep.robustness_value_rv is not None and dml_rep.robustness_value_rv > 0.5

    # 2SLS IV recovers true causal effect under heavy unobserved confounding where naive OLS fails
    U_conf = rng.normal(0, 1.5, n)
    Z_inst = rng.normal(0, 1.0, n)
    A_endo = 1.2 * Z_inst + 1.5 * U_conf + rng.normal(0, 0.5, n)
    true_iv_theta = 0.80
    Y_endo = true_iv_theta * A_endo + 2.0 * U_conf + rng.normal(0, 0.5, n)
    iv_rep = InstrumentalVariables2SLS().estimate(Z_inst, A_endo, Y_endo)
    assert abs(iv_rep.estimate - true_iv_theta) < 0.15
    assert iv_rep.refutation_passed is True  # first-stage F >> 10

    # Weak instrument must trigger warning and refutation_passed=False
    Z_weak = rng.normal(0, 1.0, n)
    iv_weak = InstrumentalVariables2SLS().estimate(Z_weak, A_endo, Y_endo)
    assert iv_weak.refutation_passed is False
    assert any("Weak instrument" in w for w in iv_weak.warnings)

    # Difference-in-Differences recovers ATT and verifies parallel trends
    treated = rng.integers(0, 2, size=1000)
    post = rng.integers(0, 2, size=1000)
    time_idx = np.where(post == 0, rng.integers(0, 5, size=1000), rng.integers(5, 10, size=1000))
    true_att = 2.4
    y_did = 1.0 + 0.8 * treated + 0.5 * post + true_att * (treated * post) + rng.normal(0, 0.5, size=1000)
    did_rep = DifferenceInDifferencesEstimator().estimate(y_did, treated, post, pre_time_index=time_idx)
    assert abs(did_rep.estimate - true_att) < 0.25
    assert did_rep.refutation_passed is True

    # PC Causal Discovery recovers unshielded collider A -> C <- B
    a_v = rng.normal(0, 1, 2000)
    b_v = rng.normal(0, 1, 2000)
    c_v = 0.9 * a_v + 0.9 * b_v + rng.normal(0, 0.4, 2000)
    disc = PCStyleCausalDiscovery(alpha=0.01, max_cond_size=1).discover(
        np.column_stack([a_v, b_v, c_v]), ["A", "B", "C"]
    )
    assert ("A", "C") in disc.directed_edges and ("B", "C") in disc.directed_edges

    # Engine 05 governed assessment & decomposition
    eng5 = CausalFinancialIntelligenceEngine(seed=42)
    decomp = eng5.decompose_credit_deterioration(
        borrower_treatment=factual["borrower_leverage"],
        macro_treatment=factual["macro_rate_shock"],
        confounders=factual["counterparty_stress"][:, None],
        credit_outcome=factual["credit_distress"],
    )
    assert decomp.estimated_macro_share + decomp.estimated_borrower_share == pytest.approx(1.0, abs=1e-3)
    assess = eng5.assess("portfolio_corp", datetime.now(timezone.utc), {"causal_report": dml_rep})
    assert assess.engine_id == "engine_05_causal"
    assert assess.requires_human_review is True
