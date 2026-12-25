"""Forward Stress Testing and Reverse Stress Testing (Capital Breach Root-Finding)."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel
from scipy.optimize import brentq

from models.credit_risk.pd_models import PitTtcConverter
from models.systemic_risk.portfolio_copula import (
    CorrelatedPortfolioSimulator,
    PortfolioLossDistribution,
)


class ReverseStressResult(BaseModel):
    capital_buffer: float
    risk_measure: str
    baseline_risk_value: float
    breach_macro_z: float | None
    breach_achieved: bool
    implied_stressed_mean_pd: float
    implied_stressed_lgd_addon: float
    loss_at_breach: float


class PortfolioStressTester:
    """Runs forward macro/correlation stress scenarios and reverse stress tests to capital breach."""

    def __init__(self, asset_correlation: float = 0.18, seed: int = 42) -> None:
        self.asset_correlation = asset_correlation
        self.seed = seed
        self.pit_ttc = PitTtcConverter(asset_correlation=asset_correlation)
        self.sim = CorrelatedPortfolioSimulator(seed=seed)

    def run_forward_stress(
        self,
        pds_ttc: np.ndarray,
        lgds: np.ndarray,
        eads: np.ndarray,
        macro_z: float,
        copula: str = "t",
        df_t: float = 5.0,
        correlation_override: float | None = None,
        n_simulations: int = 4_000,
    ) -> PortfolioLossDistribution:
        stressed_pds = self.pit_ttc.ttc_to_pit(pds_ttc, macro_z=macro_z)
        lgd_addon = min(0.20, 0.04 * max(0.0, -macro_z))
        stressed_lgds = np.clip(np.asarray(lgds, dtype=np.float64) + lgd_addon, 0.0, 1.0)
        rho = correlation_override if correlation_override is not None else self.asset_correlation
        dist, _ = self.sim.simulate(
            stressed_pds,
            stressed_lgds,
            eads,
            copula=copula,
            asset_correlation=rho,
            df_t=df_t,
            n_simulations=n_simulations,
        )
        return dist

    def reverse_stress_test(
        self,
        pds_ttc: np.ndarray,
        lgds: np.ndarray,
        eads: np.ndarray,
        capital_buffer: float,
        risk_measure: str = "es_99",
        n_simulations: int = 2_500,
    ) -> ReverseStressResult:
        """Find the smallest adverse macro shock |z*| (z* <= 0) causing portfolio loss >= capital_buffer."""
        pds_arr = np.asarray(pds_ttc, dtype=np.float64)
        lgds_arr = np.asarray(lgds, dtype=np.float64)
        eads_arr = np.asarray(eads, dtype=np.float64)

        def _risk_at_z(z: float) -> float:
            dist = self.run_forward_stress(
                pds_arr, lgds_arr, eads_arr, macro_z=z, n_simulations=n_simulations
            )
            return float(getattr(dist, risk_measure))

        base_val = _risk_at_z(0.0)
        if base_val >= capital_buffer:
            return ReverseStressResult(
                capital_buffer=round(capital_buffer, 2),
                risk_measure=risk_measure,
                baseline_risk_value=round(base_val, 2),
                breach_macro_z=0.0,
                breach_achieved=True,
                implied_stressed_mean_pd=round(float(np.mean(pds_arr)), 5),
                implied_stressed_lgd_addon=0.0,
                loss_at_breach=round(base_val, 2),
            )

        extreme_z = -5.5
        extreme_val = _risk_at_z(extreme_z)
        if extreme_val < capital_buffer:
            return ReverseStressResult(
                capital_buffer=round(capital_buffer, 2),
                risk_measure=risk_measure,
                baseline_risk_value=round(base_val, 2),
                breach_macro_z=None,
                breach_achieved=False,
                implied_stressed_mean_pd=round(
                    float(np.mean(self.pit_ttc.ttc_to_pit(pds_arr, macro_z=extreme_z))), 5
                ),
                implied_stressed_lgd_addon=round(min(0.20, 0.04 * abs(extreme_z)), 4),
                loss_at_breach=round(extreme_val, 2),
            )

        z_star = float(
            brentq(lambda z: _risk_at_z(z) - capital_buffer, extreme_z, 0.0, xtol=0.04, maxiter=25)
        )
        stressed_pd = float(np.mean(self.pit_ttc.ttc_to_pit(pds_arr, macro_z=z_star)))
        addon = min(0.20, 0.04 * max(0.0, -z_star))
        return ReverseStressResult(
            capital_buffer=round(capital_buffer, 2),
            risk_measure=risk_measure,
            baseline_risk_value=round(base_val, 2),
            breach_macro_z=round(z_star, 4),
            breach_achieved=True,
            implied_stressed_mean_pd=round(stressed_pd, 5),
            implied_stressed_lgd_addon=round(addon, 4),
            loss_at_breach=round(_risk_at_z(z_star), 2),
        )
