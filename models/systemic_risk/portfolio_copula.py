"""Portfolio Credit Risk: Copulas (Gaussian & Student-t), Merton/CIR, EVT-GPD, VaR/ES & Backtesting."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel
from scipy.stats import chi2, genpareto, norm, t as student_t


class PortfolioLossDistribution(BaseModel):
    model_name: str
    n_obligors: int
    n_simulations: int
    total_ead: float
    expected_loss: float
    loss_std: float
    var_95: float
    var_99: float
    es_95: float
    es_99: float
    var_999: float
    es_999: float
    evt_gpd_es_999: float
    concentration_hhi: float


class TailBacktestReport(BaseModel):
    alpha: float
    n_obs: int
    n_exceedances: int
    expected_exceedances: float
    exceedance_rate: float
    kupiec_lr_stat: float
    kupiec_p_value: float
    christoffersen_ind_p_value: float
    es_mean_exceedance_ratio: float
    passed_at_05: bool


def concentration_hhi(exposures: np.ndarray) -> float:
    """Herfindahl-Hirschman concentration index in [1/N, 1] over obligor exposures."""
    e = np.maximum(0.0, np.asarray(exposures, dtype=np.float64))
    tot = float(np.sum(e))
    if tot <= 0.0:
        return 0.0
    shares = e / tot
    return float(np.sum(shares**2))


def evt_gpd_tail_es(losses: np.ndarray, threshold_quantile: float = 0.95, alpha: float = 0.999) -> float:
    """Extreme Value Theory Peaks-Over-Threshold (GPD) Expected Shortfall at extreme quantile `alpha`."""
    arr = np.asarray(losses, dtype=np.float64)
    u = float(np.quantile(arr, threshold_quantile))
    exceedances = arr[arr > u] - u
    emp_es = float(np.mean(arr[arr >= np.quantile(arr, alpha)]))
    if len(exceedances) < 25:
        return emp_es

    try:
        xi, _, beta = genpareto.fit(exceedances, floc=0.0)
        # Bound shape xi < 0.75 so finite mean ES exists stably
        if not np.isfinite(xi) or not np.isfinite(beta) or beta <= 0.0 or xi >= 0.75:
            return emp_es
        p_u = len(exceedances) / float(len(arr))
        ratio = (1.0 - alpha) / max(1e-9, p_u)
        if abs(xi) < 1e-4:
            var_a = u - beta * np.log(max(1e-12, ratio))
            es_a = var_a + beta
        else:
            var_a = u + (beta / xi) * (ratio ** (-xi) - 1.0)
            es_a = (var_a + beta - xi * u) / (1.0 - xi)
        if not np.isfinite(es_a) or es_a < u:
            return emp_es
        return float(es_a)
    except Exception:
        return emp_es


def summarize_loss_draws(
    model_name: str,
    losses: np.ndarray,
    eads: np.ndarray,
) -> PortfolioLossDistribution:
    arr = np.asarray(losses, dtype=np.float64)
    v95 = float(np.quantile(arr, 0.95))
    v99 = float(np.quantile(arr, 0.99))
    v999 = float(np.quantile(arr, 0.999))
    es95 = float(np.mean(arr[arr >= v95]))
    es99 = float(np.mean(arr[arr >= v99]))
    es999 = float(np.mean(arr[arr >= v999]))
    evt_es = evt_gpd_tail_es(arr, threshold_quantile=0.95, alpha=0.999)

    return PortfolioLossDistribution(
        model_name=model_name,
        n_obligors=len(eads),
        n_simulations=len(arr),
        total_ead=round(float(np.sum(eads)), 2),
        expected_loss=round(float(np.mean(arr)), 2),
        loss_std=round(float(np.std(arr)), 2),
        var_95=round(v95, 2),
        var_99=round(v99, 2),
        es_95=round(es95, 2),
        es_99=round(es99, 2),
        var_999=round(v999, 2),
        es_999=round(es999, 2),
        evt_gpd_es_999=round(evt_es, 2),
        concentration_hhi=round(concentration_hhi(eads), 6),
    )


class CorrelatedPortfolioSimulator:
    """Monte Carlo Credit Portfolio Simulator supporting Independent, Gaussian, and Student-t Copulas."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def simulate(
        self,
        pds: np.ndarray,
        lgds: np.ndarray,
        eads: np.ndarray,
        copula: str = "t",
        asset_correlation: float = 0.18,
        df_t: float = 5.0,
        lgd_vol: float = 0.12,
        n_simulations: int = 10_000,
    ) -> tuple[PortfolioLossDistribution, np.ndarray]:
        """Simulate correlated portfolio losses L = sum_i EAD_i * LGD_i * I(Z_i <= threshold_i)."""
        pd_arr = np.clip(np.asarray(pds, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        lgd_arr = np.clip(np.asarray(lgds, dtype=np.float64), 0.01, 1.0)
        ead_arr = np.maximum(0.0, np.asarray(eads, dtype=np.float64))
        n = len(pd_arr)
        rng = np.random.default_rng(self.seed)

        # Chunk simulations to keep memory bounded even for 30,000 obligors x 10,000 sims
        chunk = max(100, min(n_simulations, 50_000_000 // max(1, n * 8)))
        losses = np.empty(n_simulations, dtype=np.float64)

        sqrt_rho = float(np.sqrt(max(0.0, min(0.99, asset_correlation))))
        sqrt_1m = float(np.sqrt(max(1e-6, 1.0 - asset_correlation)))

        if copula == "independent":
            thresh = norm.ppf(pd_arr)
        elif copula == "gaussian":
            thresh = norm.ppf(pd_arr)
        elif copula == "t":
            thresh = student_t.ppf(pd_arr, df=df_t)
        else:
            raise ValueError("copula must be 'independent', 'gaussian', or 't'")

        pos = 0
        while pos < n_simulations:
            m = min(chunk, n_simulations - pos)
            eps = rng.standard_normal(size=(m, n))
            if copula == "independent":
                z = eps
                sys_m = np.zeros(m, dtype=np.float64)
            elif copula == "gaussian":
                sys_m = rng.standard_normal(size=m)
                z = sqrt_rho * sys_m[:, None] + sqrt_1m * eps
            else:
                # Student-t factor copula: Z_i = (sqrt(rho)*M + sqrt(1-rho)*eps_i) / sqrt(W / nu)
                sys_m = rng.standard_normal(size=m)
                chi = rng.chisquare(df=df_t, size=m)
                scale = np.sqrt(df_t / np.maximum(1e-6, chi))
                z = (sqrt_rho * sys_m[:, None] + sqrt_1m * eps) * scale[:, None]

            defaults = (z <= thresh[None, :]).astype(np.float64)
            # Downturn stochastic LGD correlated negatively with systematic macro factor M
            lgd_shift = np.clip(-0.35 * lgd_vol * sys_m, -0.15, 0.25)
            eff_lgd = np.clip(lgd_arr[None, :] + lgd_shift[:, None], 0.05, 1.0)
            losses[pos : pos + m] = np.sum(defaults * eff_lgd * ead_arr[None, :], axis=1)
            pos += m

        label = f"{copula}_copula(rho={asset_correlation:.2f}" + (
            f",df={df_t:.0f})" if copula == "t" else ")"
        )
        return summarize_loss_draws(label, losses, ead_arr), losses


def merton_distance_to_default(
    asset_value: np.ndarray,
    debt_face: np.ndarray,
    asset_vol: np.ndarray,
    drift: float = 0.04,
    horizon_years: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Structural Merton model: returns (distance_to_default, structural_pd)."""
    v = np.maximum(1e-6, np.asarray(asset_value, dtype=np.float64))
    d = np.maximum(1e-6, np.asarray(debt_face, dtype=np.float64))
    sig = np.maximum(1e-4, np.asarray(asset_vol, dtype=np.float64))
    dd = (np.log(v / d) + (drift - 0.5 * sig**2) * horizon_years) / (sig * np.sqrt(horizon_years))
    pd_struct = norm.cdf(-dd)
    return dd, np.clip(pd_struct, 1e-6, 1.0 - 1e-6)


def simulate_cir_default_intensity(
    lambda0: float = 0.02,
    kappa: float = 0.5,
    theta: float = 0.03,
    sigma: float = 0.08,
    horizon_years: float = 3.0,
    dt: float = 1.0 / 12.0,
    n_paths: int = 500,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Reduced-form Cox-Ingersoll-Ross stochastic default intensity simulator.
    Returns (intensity_paths [n_paths, steps], cumulative_default_prob_paths [n_paths, steps]).
    """
    rng = np.random.default_rng(seed)
    steps = max(2, int(round(horizon_years / dt)))
    lam = np.zeros((n_paths, steps), dtype=np.float64)
    lam[:, 0] = max(1e-5, lambda0)
    sqrt_dt = np.sqrt(dt)
    for t in range(1, steps):
        prev = np.maximum(0.0, lam[:, t - 1])
        dw = rng.standard_normal(n_paths) * sqrt_dt
        nxt = prev + kappa * (theta - prev) * dt + sigma * np.sqrt(prev) * dw
        lam[:, t] = np.maximum(1e-6, nxt)
    cum_int = np.cumsum(lam * dt, axis=1)
    cum_pd = 1.0 - np.exp(-cum_int)
    return lam, cum_pd


def backtest_tail_risk(
    realized_losses: np.ndarray,
    var_forecasts: np.ndarray,
    es_forecasts: np.ndarray,
    alpha: float = 0.95,
) -> TailBacktestReport:
    """Kupiec POF unconditional coverage + Christoffersen independence + ES exceedance backtest."""
    y = np.asarray(realized_losses, dtype=np.float64)
    v = np.asarray(var_forecasts, dtype=np.float64)
    es = np.asarray(es_forecasts, dtype=np.float64)
    n = len(y)
    exc = (y > v).astype(np.int64)
    x = int(np.sum(exc))
    p_target = 1.0 - alpha
    p_hat = x / max(1, n)

    # Kupiec Likelihood Ratio test for H0: p_hat == 1 - alpha
    if x == 0:
        lr_pof = -2.0 * n * np.log(max(1e-12, 1.0 - p_target))
    elif x == n:
        lr_pof = -2.0 * n * np.log(max(1e-12, p_target))
    else:
        ll_null = (n - x) * np.log(max(1e-12, 1.0 - p_target)) + x * np.log(max(1e-12, p_target))
        ll_alt = (n - x) * np.log(max(1e-12, 1.0 - p_hat)) + x * np.log(max(1e-12, p_hat))
        lr_pof = max(0.0, -2.0 * (ll_null - ll_alt))
    kupiec_p = float(1.0 - chi2.cdf(lr_pof, df=1))

    # Christoffersen independence test on exceedance transitions (0/1 Markov chain)
    n00 = int(np.sum((exc[:-1] == 0) & (exc[1:] == 0)))
    n01 = int(np.sum((exc[:-1] == 0) & (exc[1:] == 1)))
    n10 = int(np.sum((exc[:-1] == 1) & (exc[1:] == 0)))
    n11 = int(np.sum((exc[:-1] == 1) & (exc[1:] == 1)))
    if (n01 + n11) == 0 or (n00 + n10) == 0 or (n00 + n01) == 0 or (n10 + n11) == 0:
        ind_p = 1.0
    else:
        pi0 = n01 / (n00 + n01)
        pi1 = n11 / (n10 + n11)
        pi = (n01 + n11) / (n00 + n01 + n10 + n11)

        def _safe_term(cnt: int, prob: float) -> float:
            return cnt * np.log(max(1e-12, prob)) if cnt > 0 else 0.0

        ll_ind = _safe_term(n00 + n10, 1.0 - pi) + _safe_term(n01 + n11, pi)
        ll_dep = (
            _safe_term(n00, 1.0 - pi0)
            + _safe_term(n01, pi0)
            + _safe_term(n10, 1.0 - pi1)
            + _safe_term(n11, pi1)
        )
        lr_ind = max(0.0, -2.0 * (ll_ind - ll_dep))
        ind_p = float(1.0 - chi2.cdf(lr_ind, df=1))

    # Expected Shortfall calibration ratio: mean(realized / ES) on exceedance days (~1.0 ideal)
    if x > 0:
        es_ratio = float(np.mean(y[exc == 1] / np.maximum(1e-8, es[exc == 1])))
    else:
        es_ratio = 0.0

    return TailBacktestReport(
        alpha=alpha,
        n_obs=n,
        n_exceedances=x,
        expected_exceedances=round(n * p_target, 2),
        exceedance_rate=round(p_hat, 4),
        kupiec_lr_stat=round(float(lr_pof), 4),
        kupiec_p_value=round(kupiec_p, 4),
        christoffersen_ind_p_value=round(ind_p, 4),
        es_mean_exceedance_ratio=round(es_ratio, 4),
        passed_at_05=bool(kupiec_p >= 0.05),
    )
