"""Scientific tests for Phase 8 — Engine 08 Portfolio & Systemic Risk Intelligence."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from models.systemic_risk.contagion import DebtRankContagionModel, EisenbergNoeClearingEngine
from models.systemic_risk.engine import PortfolioSystemicRiskEngine
from models.systemic_risk.portfolio_copula import (
    CorrelatedPortfolioSimulator,
    backtest_tail_risk,
    concentration_hhi,
    merton_distance_to_default,
    simulate_cir_default_intensity,
)
from models.systemic_risk.stress_testing import PortfolioStressTester


@pytest.mark.scientific
def test_copula_tail_hierarchy_merton_cir_and_backtesting() -> None:
    rng = np.random.default_rng(42)
    n = 300
    pds = rng.uniform(0.02, 0.08, size=n)
    lgds = np.full(n, 0.50)
    eads = rng.uniform(10_000, 100_000, size=n)

    sim = CorrelatedPortfolioSimulator(seed=42)
    ind, _ = sim.simulate(pds, lgds, eads, copula="independent", n_simulations=4000)
    gauss, _ = sim.simulate(pds, lgds, eads, copula="gaussian", asset_correlation=0.20, n_simulations=4000)
    t_cop, _ = sim.simulate(pds, lgds, eads, copula="t", asset_correlation=0.20, df_t=4.0, n_simulations=4000)

    # Tail dependence hierarchy: Student-t > Gaussian > Independent at 99.9% ES
    assert t_cop.es_999 > gauss.es_999 > ind.es_999
    assert t_cop.es_99 >= t_cop.var_99
    assert t_cop.evt_gpd_es_999 > t_cop.var_95
    assert 1.0 / n <= concentration_hhi(eads) <= 1.0

    # Merton structural Distance-to-Default: higher leverage => lower DD & higher PD
    dd, pd_s = merton_distance_to_default(
        asset_value=np.array([200.0, 110.0]),
        debt_face=np.array([100.0, 100.0]),
        asset_vol=np.array([0.25, 0.25]),
    )
    assert dd[0] > dd[1] and pd_s[0] < pd_s[1]

    # CIR stochastic intensity remains strictly positive & yields valid cumulative PDs
    lam, cum_pd = simulate_cir_default_intensity(n_paths=200, seed=42)
    assert np.all(lam > 0.0)
    assert np.all((cum_pd >= 0.0) & (cum_pd <= 1.0))

    # Kupiec backtest passes on calibrated draws and fails on severely under-reserved VaR
    draws = rng.normal(0.0, 1.0, size=500)
    bt_good = backtest_tail_risk(draws, np.full(500, 1.645), np.full(500, 2.06), alpha=0.95)
    bt_bad = backtest_tail_risk(draws, np.full(500, 0.30), np.full(500, 0.50), alpha=0.95)
    assert bt_good.passed_at_05 is True
    assert bt_bad.passed_at_05 is False


@pytest.mark.scientific
def test_reverse_stress_eisenberg_noe_debtrank_and_engine_assess() -> None:
    rng = np.random.default_rng(7)
    n = 200
    pds = np.full(n, 0.04)
    lgds = np.full(n, 0.45)
    eads = np.full(n, 50_000.0)
    tot_ead = float(np.sum(eads))

    tester = PortfolioStressTester(asset_correlation=0.18, seed=7)
    rev = tester.reverse_stress_test(pds, lgds, eads, capital_buffer=tot_ead * 0.28, risk_measure="es_99", n_simulations=1500)
    assert rev.breach_achieved is True
    assert rev.breach_macro_z is not None and rev.breach_macro_z < 0.0
    assert rev.implied_stressed_mean_pd > 0.04

    # Eisenberg-Noe clearing cascade fixed-point verification
    insts = ["Corp", "Bank1", "Bank2"]
    L = np.array([[0.0, 100.0, 0.0], [0.0, 0.0, 90.0], [0.0, 0.0, 0.0]])
    ext = np.array([10.0, 20.0, 50.0])  # Corp defaults -> Bank1 gets 10+20=30 < 90 -> Bank1 defaults too!
    en = EisenbergNoeClearingEngine().clear(insts, L, ext)
    assert "Corp" in en.defaulted_institutions and "Bank1" in en.defaulted_institutions
    assert "Bank2" not in en.defaulted_institutions
    assert en.clearing_ratios["Corp"] == pytest.approx(0.10, abs=1e-3)
    assert en.clearing_ratios["Bank1"] == pytest.approx(30.0 / 90.0, abs=1e-3)

    # DebtRank systemic importance: Corp causes Bank1 & Bank2 erosion; Bank2 has zero downstream impact
    dr_list = DebtRankContagionModel().rank_systemic_importance(insts, L.T, np.array([50.0, 50.0, 50.0]))
    assert dr_list[0].shocked_entity == "Corp"
    assert dr_list[0].system_debtrank > 0.30
    assert dr_list[-1].shocked_entity == "Bank2"
    assert dr_list[-1].system_debtrank == 0.0

    # Governed Engine 08 assessment
    eng = PortfolioSystemicRiskEngine(asset_correlation=0.18, seed=7)
    assessment = eng.assess(
        entity_id="corporate_book",
        as_of=datetime.now(timezone.utc),
        context={"pds": pds, "lgds": lgds, "eads": eads, "capital_buffer": tot_ead * 0.15, "n_simulations": 2000},
    )
    assert assessment.engine_id == "engine_08_systemic_risk"
    assert assessment.requires_human_review is True
    assert assessment.evidence["tail_multiplier_t_vs_gaussian"] >= 1.0
