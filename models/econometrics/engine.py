"""Engine 04 — Macroeconomic & Financial Econometrics + Credit Stress Propagation Engine."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
from pydantic import BaseModel

from astraea.interfaces import (
    DecisionRecommendation,
    EngineAssessment,
    RiskScale,
    UncertaintyEstimate,
)
from models.credit_risk.lgd_ead_ecl import IFRS9ECLCalculator
from models.credit_risk.pd_models import PitTtcConverter
from models.econometrics.local_projections import LocalProjectionResult, LocalProjectionsEstimator
from models.econometrics.regimes_and_volatility import (
    DynamicFactorMacroModel,
    GARCHVolatilityModel,
    MarkovRegimeDetector,
)
from models.econometrics.var_models import BayesianVARModel, FrequentistVARModel


class MacroStressPropagationResult(BaseModel):
    scenario_name: str
    rate_shock_bps: float
    unemployment_shock_pct: float
    implied_macro_z: float
    baseline_portfolio_pd: float
    stressed_portfolio_pd: float
    baseline_portfolio_ecl: float
    stressed_portfolio_ecl: float
    ecl_uplift_ratio: float
    predicted_delinquency_shift_pct: float


class MacroEconometricsEngine:
    """Engine 04: Connects macroeconomic regimes & shocks to borrower PD, LGD, EAD, and ECL."""

    engine_id: str = "engine_04_econometrics"
    scale: RiskScale = RiskScale.MACRO

    def __init__(self, lags: int = 2, seed: int = 42) -> None:
        self.seed = seed
        self.var = FrequentistVARModel(lags=lags)
        self.bvar = BayesianVARModel(lags=lags, seed=seed)
        self.garch = GARCHVolatilityModel(variant="garch")
        self.egarch = GARCHVolatilityModel(variant="egarch")
        self.regime = MarkovRegimeDetector(k_regimes=2)
        self.dfm = DynamicFactorMacroModel(k_factors=1, factor_order=1)
        self.lp = LocalProjectionsEstimator()
        self.pit_ttc = PitTtcConverter(asset_correlation=0.15)
        self.ecl_calc = IFRS9ECLCalculator()
        self.columns: list[str] = []
        self._delinq_irf_unemp: LocalProjectionResult | None = None
        self._delinq_irf_rate: LocalProjectionResult | None = None
        self._fitted = False

    def fit(
        self,
        macro_matrix: np.ndarray,
        columns: list[str],
        delinquency_series: np.ndarray,
        rate_col: str = "FEDFUNDS",
        unemp_col: str = "UNRATE",
    ) -> MacroEconometricsEngine:
        arr = np.asarray(macro_matrix, dtype=np.float64)
        self.columns = list(columns)
        self.var.fit(arr, self.columns)
        self.bvar.fit(arr, self.columns)
        self.dfm.fit(arr, self.columns)

        delinq = np.asarray(delinquency_series, dtype=np.float64)
        self.regime.fit(delinq, higher_is_stress=True)
        self.garch.fit(np.diff(delinq))
        self.egarch.fit(np.diff(delinq))

        if unemp_col in self.columns:
            u_idx = self.columns.index(unemp_col)
            du = np.diff(arr[:, u_idx], prepend=arr[0, u_idx])
            self._delinq_irf_unemp = self.lp.estimate(
                outcome=delinq,
                shock=du,
                max_horizon=6,
                outcome_name="bank_delinquency_rate",
                shock_name=f"delta_{unemp_col}",
            )
        if rate_col in self.columns:
            r_idx = self.columns.index(rate_col)
            dr = np.diff(arr[:, r_idx], prepend=arr[0, r_idx])
            self._delinq_irf_rate = self.lp.estimate(
                outcome=delinq,
                shock=dr,
                max_horizon=6,
                outcome_name="bank_delinquency_rate",
                shock_name=f"delta_{rate_col}",
            )
        self._fitted = True
        return self

    def propagate_credit_stress(
        self,
        scenario_name: str,
        borrower_ttc_pds: np.ndarray,
        borrower_lgds: np.ndarray,
        borrower_eads: np.ndarray,
        rate_shock_bps: float = 200.0,
        unemployment_shock_pct: float = 2.0,
    ) -> MacroStressPropagationResult:
        """Propagate interest-rate and unemployment shocks into borrower PD, LGD, and portfolio ECL."""
        if not self._fitted:
            raise RuntimeError("MacroEconometricsEngine must be fitted before stress propagation.")

        pds = np.clip(np.asarray(borrower_ttc_pds, dtype=np.float64), 1e-5, 0.99)
        lgds = np.clip(np.asarray(borrower_lgds, dtype=np.float64), 0.05, 0.99)
        eads = np.maximum(0.0, np.asarray(borrower_eads, dtype=np.float64))

        # Translate macro shock into estimated delinquency shift via fitted Local Projections
        delinq_shift = 0.0
        if self._delinq_irf_unemp is not None:
            peak_u = max(r.beta_response for r in self._delinq_irf_unemp.irf)
            delinq_shift += max(0.0, peak_u) * unemployment_shock_pct
        if self._delinq_irf_rate is not None:
            peak_r = max(r.beta_response for r in self._delinq_irf_rate.irf)
            delinq_shift += max(0.0, peak_r) * (rate_shock_bps / 100.0)

        # Convert combined macro severity into latent Vasicek macro factor z < 0 (adverse stress)
        macro_z = -(0.55 * unemployment_shock_pct + 0.25 * (rate_shock_bps / 100.0))
        stressed_pds = self.pit_ttc.ttc_to_pit(pds, macro_z=macro_z)
        lgd_downturn_addon = min(0.18, 0.03 * max(0.0, -macro_z))
        stressed_lgds = np.clip(lgds + lgd_downturn_addon, 0.0, 1.0)

        base_ecl = float(np.sum(pds * lgds * eads))
        stress_ecl = float(np.sum(stressed_pds * stressed_lgds * eads))
        uplift = stress_ecl / max(1.0, base_ecl)

        return MacroStressPropagationResult(
            scenario_name=scenario_name,
            rate_shock_bps=rate_shock_bps,
            unemployment_shock_pct=unemployment_shock_pct,
            implied_macro_z=round(float(macro_z), 4),
            baseline_portfolio_pd=round(float(np.mean(pds)), 5),
            stressed_portfolio_pd=round(float(np.mean(stressed_pds)), 5),
            baseline_portfolio_ecl=round(base_ecl, 2),
            stressed_portfolio_ecl=round(stress_ecl, 2),
            ecl_uplift_ratio=round(float(uplift), 4),
            predicted_delinquency_shift_pct=round(float(delinq_shift), 4),
        )

    def assess(
        self,
        entity_id: str,
        as_of: datetime,
        context: dict[str, Any],
    ) -> EngineAssessment:
        assert self.regime.report is not None
        stress_p = self.regime.report.current_stress_prob
        draws = self.bvar.forecast_draws(steps=4, n_draws=200)
        epistemic = float(np.mean(np.std(draws[:, -1, :], axis=0)))
        aleatoric = float(np.sqrt(max(0.0, stress_p * (1.0 - stress_p))))

        return EngineAssessment(
            engine_id=self.engine_id,
            scale=self.scale,
            entity_id=entity_id,
            as_of=as_of,
            point_estimate=stress_p,
            metric_name="macro_stress_regime_probability",
            uncertainty=UncertaintyEstimate(
                epistemic=round(epistemic, 4),
                aleatoric=round(aleatoric, 4),
                total=round(float(np.sqrt(epistemic**2 + aleatoric**2)), 4),
            ),
            recommendation=(
                DecisionRecommendation.HUMAN_REVIEW_REQUIRED
                if stress_p >= 0.5
                else DecisionRecommendation.MONITOR
            ),
            evidence={
                "regime_means": self.regime.report.regime_means,
                "dynamic_factor_loadings": self.dfm.loadings,
                "garch_persistence": self.garch.result.persistence if self.garch.result else None,
            },
            assumptions=[
                "Macroeconomic series aligned without future revision leakage",
                "Local projection SEs computed with Newey-West HAC autocorrelation adjustment",
            ],
            requires_human_review=True,
        )
