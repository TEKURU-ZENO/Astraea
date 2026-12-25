"""Volatility (GARCH/EGARCH), Cointegration, Markov-Switching Regimes, and Dynamic Factor Models."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel
from scipy.optimize import minimize


class GARCHResult(BaseModel):
    model_type: str
    omega: float
    alpha: float
    beta: float
    gamma_asymmetry: float = 0.0
    persistence: float
    log_likelihood: float
    conditional_vol: list[float]


class GARCHVolatilityModel:
    """Exact Gaussian QMLE GARCH(1,1) and asymmetric EGARCH(1,1) volatility models."""

    def __init__(self, variant: str = "garch") -> None:
        if variant not in ("garch", "egarch"):
            raise ValueError("variant must be 'garch' or 'egarch'")
        self.variant = variant
        self.result: GARCHResult | None = None

    def fit(self, series: np.ndarray) -> GARCHVolatilityModel:
        y = np.asarray(series, dtype=np.float64)
        eps = y - np.mean(y)
        var0 = max(1e-6, float(np.var(eps)))
        t_len = len(eps)

        if self.variant == "garch":
            def _neg_ll(params: np.ndarray) -> float:
                omega, alpha, beta = params
                if omega <= 1e-8 or alpha < 0.0 or beta < 0.0 or alpha + beta >= 0.999:
                    return 1e12
                sigma2 = np.empty(t_len, dtype=np.float64)
                sigma2[0] = var0
                for t in range(1, t_len):
                    sigma2[t] = omega + alpha * (eps[t - 1] ** 2) + beta * sigma2[t - 1]
                sigma2 = np.maximum(1e-10, sigma2)
                return float(0.5 * np.sum(np.log(2.0 * np.pi * sigma2) + (eps**2) / sigma2))

            init = np.array([var0 * 0.05, 0.12, 0.80])
            opt = minimize(_neg_ll, init, method="Nelder-Mead", options={"maxiter": 600})
            omega, alpha, beta = opt.x
            if omega <= 1e-8 or alpha < 0 or beta < 0 or alpha + beta >= 0.999:
                omega, alpha, beta = var0 * 0.05, 0.10, 0.82

            sigma2 = np.empty(t_len, dtype=np.float64)
            sigma2[0] = var0
            for t in range(1, t_len):
                sigma2[t] = omega + alpha * (eps[t - 1] ** 2) + beta * sigma2[t - 1]
            sigma2 = np.maximum(1e-10, sigma2)
            ll = -float(0.5 * np.sum(np.log(2.0 * np.pi * sigma2) + (eps**2) / sigma2))
            self.result = GARCHResult(
                model_type="GARCH(1,1)",
                omega=float(omega),
                alpha=float(alpha),
                beta=float(beta),
                persistence=float(alpha + beta),
                log_likelihood=ll,
                conditional_vol=np.sqrt(sigma2).tolist(),
            )
        else:
            # EGARCH(1,1): log(h_t) = omega + alpha*(|z_{t-1}| - sqrt(2/pi)) + gamma*z_{t-1} + beta*log(h_{t-1})
            c_norm = float(np.sqrt(2.0 / np.pi))

            def _neg_ll_eg(params: np.ndarray) -> float:
                omega, alpha, gamma, beta = params
                if abs(beta) >= 0.995 or abs(alpha) > 2.0 or abs(gamma) > 2.0:
                    return 1e12
                log_h = np.empty(t_len, dtype=np.float64)
                log_h[0] = float(np.log(var0))
                for t in range(1, t_len):
                    z_prev = eps[t - 1] / np.exp(0.5 * np.clip(log_h[t - 1], -20.0, 20.0))
                    log_h[t] = np.clip(
                        omega + alpha * (abs(z_prev) - c_norm) + gamma * z_prev + beta * log_h[t - 1],
                        -20.0,
                        20.0,
                    )
                h = np.exp(log_h)
                return float(0.5 * np.sum(np.log(2.0 * np.pi * h) + (eps**2) / h))

            init = np.array([float(np.log(var0)) * 0.15, 0.15, -0.05, 0.85])
            opt = minimize(_neg_ll_eg, init, method="Nelder-Mead", options={"maxiter": 800})
            omega, alpha, gamma, beta = opt.x
            if abs(beta) >= 0.995:
                omega, alpha, gamma, beta = init

            log_h = np.empty(t_len, dtype=np.float64)
            log_h[0] = float(np.log(var0))
            for t in range(1, t_len):
                z_prev = eps[t - 1] / np.exp(0.5 * np.clip(log_h[t - 1], -20.0, 20.0))
                log_h[t] = np.clip(
                    omega + alpha * (abs(z_prev) - c_norm) + gamma * z_prev + beta * log_h[t - 1],
                    -20.0,
                    20.0,
                )
            h = np.exp(log_h)
            ll = -float(0.5 * np.sum(np.log(2.0 * np.pi * h) + (eps**2) / h))
            self.result = GARCHResult(
                model_type="EGARCH(1,1)",
                omega=float(omega),
                alpha=float(alpha),
                beta=float(beta),
                gamma_asymmetry=float(gamma),
                persistence=float(abs(beta)),
                log_likelihood=ll,
                conditional_vol=np.sqrt(h).tolist(),
            )
        return self


class CointegrationReport(BaseModel):
    series_x: str
    series_y: str
    adf_pvalue_x: float
    adf_pvalue_y: float
    coint_t_stat: float
    coint_pvalue: float
    cointegrated_at_05: bool


def engle_granger_cointegration_test(
    x: np.ndarray,
    y: np.ndarray,
    name_x: str = "x",
    name_y: str = "y",
) -> CointegrationReport:
    """Run ADF unit-root checks and Engle-Granger cointegration test between two macro series."""
    from statsmodels.tsa.stattools import adfuller, coint

    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    adf_x = float(adfuller(xa, autolag="AIC")[1])
    adf_y = float(adfuller(ya, autolag="AIC")[1])
    t_stat, p_val, _ = coint(xa, ya)
    return CointegrationReport(
        series_x=name_x,
        series_y=name_y,
        adf_pvalue_x=adf_x,
        adf_pvalue_y=adf_y,
        coint_t_stat=float(t_stat),
        coint_pvalue=float(p_val),
        cointegrated_at_05=bool(p_val < 0.05),
    )


# Backwards-compatible alias marked non-test for pytest collection
test_engle_granger_cointegration = engle_granger_cointegration_test
test_engle_granger_cointegration.__test__ = False  # type: ignore[attr-defined]


class RegimeReport(BaseModel):
    k_regimes: int
    stress_regime_index: int
    regime_means: list[float]
    transition_matrix: list[list[float]]
    smoothed_stress_prob: list[float]
    current_stress_prob: float


class MarkovRegimeDetector:
    """Markov-Switching economic regime detector (expansion vs. recession/credit stress)."""

    def __init__(self, k_regimes: int = 2) -> None:
        self.k_regimes = k_regimes
        self.report: RegimeReport | None = None

    def fit(self, series: np.ndarray, higher_is_stress: bool = True) -> MarkovRegimeDetector:
        from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

        y = np.asarray(series, dtype=np.float64)
        res = None
        mod = None
        for sw_var in (True, False):
            try:
                cand_mod = MarkovRegression(
                    y, k_regimes=self.k_regimes, trend="c", switching_variance=sw_var
                )
                cand_res = cand_mod.fit(disp=False, maxiter=200)
                if np.all(np.isfinite(cand_res.params)):
                    mod, res = cand_mod, cand_res
                    break
            except Exception:
                continue
        if mod is None or res is None:
            raise RuntimeError("MarkovRegimeDetector failed to converge on supplied series.")

        param_map = dict(zip(mod.param_names, np.asarray(res.params, dtype=np.float64)))
        means = [float(param_map[f"const[{i}]"]) for i in range(self.k_regimes)]
        stress_idx = int(np.argmax(means) if higher_is_stress else np.argmin(means))
        smoothed = np.asarray(res.smoothed_marginal_probabilities)[:, stress_idx]
        trans = np.asarray(res.regime_transition).squeeze()
        if trans.ndim == 3:
            trans = trans[:, :, 0]
        # statsmodels returns transition probabilities with columns summing to 1; transpose to row-stochastic
        row_trans = trans.T

        self.report = RegimeReport(
            k_regimes=self.k_regimes,
            stress_regime_index=stress_idx,
            regime_means=means,
            transition_matrix=row_trans.tolist(),
            smoothed_stress_prob=np.clip(smoothed, 0.0, 1.0).tolist(),
            current_stress_prob=float(np.clip(smoothed[-1], 0.0, 1.0)),
        )
        return self


class DynamicFactorMacroModel:
    """State-Space Kalman Dynamic Factor Model extracting a common latent macro stress factor."""

    def __init__(self, k_factors: int = 1, factor_order: int = 1) -> None:
        self.k_factors = k_factors
        self.factor_order = factor_order
        self.factor_series: np.ndarray | None = None
        self.loadings: dict[str, float] = {}

    def fit(self, Y: np.ndarray, columns: list[str]) -> DynamicFactorMacroModel:
        from statsmodels.tsa.statespace.dynamic_factor import DynamicFactor

        arr = np.asarray(Y, dtype=np.float64)
        std_arr = (arr - np.mean(arr, axis=0)) / (np.std(arr, axis=0) + 1e-8)
        mod = DynamicFactor(std_arr, k_factors=self.k_factors, factor_order=self.factor_order)
        res = mod.fit(disp=False, maxiter=150)

        factors = np.asarray(res.factors.smoothed, dtype=np.float64)
        f0 = factors[0] if factors.ndim == 2 else factors
        # Orient factor so positive = higher average standardized macro stress (e.g. UNRATE/spreads)
        corr_avg = float(np.mean([np.corrcoef(f0, std_arr[:, j])[0, 1] for j in range(std_arr.shape[1])]))
        sign = 1.0 if corr_avg >= 0.0 else -1.0
        self.factor_series = sign * f0
        self.loadings = {
            col: float(np.corrcoef(self.factor_series, std_arr[:, j])[0, 1])
            for j, col in enumerate(columns)
        }
        return self
