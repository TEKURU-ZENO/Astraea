"""Jorda Local Projections with Newey-West HAC standard errors for macro shock-response analysis."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel


class HorizonIRF(BaseModel):
    horizon: int
    beta_response: float
    se_hac: float
    ci_lower_95: float
    ci_upper_95: float
    p_value: float
    n_obs: int


class LocalProjectionResult(BaseModel):
    outcome_name: str
    shock_name: str
    max_horizon: int
    irf: list[HorizonIRF]

    def peak_response(self) -> HorizonIRF:
        return max(self.irf, key=lambda r: abs(r.beta_response))


class LocalProjectionsEstimator:
    """Estimates dynamic shock impulse responses via Jorda (2005) local projections:
        Y_{t+h} - Y_{t-1} = alpha_h + beta_h * Shock_t + gamma_h^T W_t + u_{t+h}
    with Newey-West HAC covariance (maxlags = h + 1).
    """

    def estimate(
        self,
        outcome: np.ndarray,
        shock: np.ndarray,
        controls: np.ndarray | None = None,
        max_horizon: int = 8,
        n_lags: int = 2,
        outcome_name: str = "credit_delinquency",
        shock_name: str = "macro_shock",
    ) -> LocalProjectionResult:
        import statsmodels.api as sm

        y = np.asarray(outcome, dtype=np.float64)
        s = np.asarray(shock, dtype=np.float64)
        t_len = len(y)
        if len(s) != t_len:
            raise ValueError("outcome and shock must have equal length")

        ctrl = np.asarray(controls, dtype=np.float64) if controls is not None else None
        irfs: list[HorizonIRF] = []

        for h in range(0, max_horizon + 1):
            start = max(1, n_lags)
            end = t_len - h
            if end - start < 12:
                break

            # Cumulative change relative to pre-shock baseline Y_{t-1}
            y_dep = y[start + h : end + h] - y[start - 1 : end - 1]
            s_cur = s[start:end]

            x_parts = [s_cur[:, None]]
            for lag in range(1, n_lags + 1):
                x_parts.append(y[start - lag : end - lag][:, None])
                x_parts.append(s[start - lag : end - lag][:, None])
            if ctrl is not None:
                c_mat = ctrl if ctrl.ndim == 2 else ctrl[:, None]
                x_parts.append(c_mat[start:end])

            X = sm.add_constant(np.hstack(x_parts), has_constant="add")
            res = sm.OLS(y_dep, X).fit(cov_type="HAC", cov_kwds={"maxlags": max(1, h + 1)})

            beta = float(res.params[1])
            se = float(res.bse[1])
            pval = float(res.pvalues[1])
            irfs.append(
                HorizonIRF(
                    horizon=h,
                    beta_response=beta,
                    se_hac=se,
                    ci_lower_95=beta - 1.96 * se,
                    ci_upper_95=beta + 1.96 * se,
                    p_value=pval,
                    n_obs=len(y_dep),
                )
            )

        return LocalProjectionResult(
            outcome_name=outcome_name,
            shock_name=shock_name,
            max_horizon=max_horizon,
            irf=irfs,
        )
