"""Frequentist VAR, Minnesota-Prior Bayesian VAR (BVAR), CRPS, and Diebold-Mariano test."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel
from scipy.stats import norm


def crps_from_ensemble(y_true: np.ndarray, forecast_draws: np.ndarray) -> float:
    """Continuous Ranked Probability Score (CRPS) for empirical predictive density draws (S, H)."""
    yt = np.asarray(y_true, dtype=np.float64)
    draws = np.asarray(forecast_draws, dtype=np.float64)
    # CRPS(F, y) = E|X - y| - 0.5 E|X - X'|
    term1 = np.mean(np.abs(draws - yt[None, :]), axis=0)
    # Fast exact sorting identity for E|X - X'|
    s = draws.shape[0]
    sorted_d = np.sort(draws, axis=0)
    weights = (2.0 * np.arange(s) - s + 1.0)[:, None]
    term2 = np.sum(weights * sorted_d, axis=0) / (s * s)
    return float(np.mean(term1 - term2))


def diebold_mariano_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    horizon: int = 1,
) -> dict[str, float]:
    """Diebold-Mariano test of equal predictive accuracy (squared error loss, Newey-West variance)."""
    yt = np.asarray(y_true, dtype=np.float64)
    ea = yt - np.asarray(pred_a, dtype=np.float64)
    eb = yt - np.asarray(pred_b, dtype=np.float64)
    d = ea**2 - eb**2  # positive => Model B has lower MSE than Model A
    n = len(d)
    d_mean = float(np.mean(d))
    d_centered = d - d_mean

    gamma0 = float(np.mean(d_centered**2))
    var_hat = gamma0
    max_lag = max(0, min(horizon - 1, n - 2))
    for k in range(1, max_lag + 1):
        gk = float(np.mean(d_centered[k:] * d_centered[:-k]))
        w = 1.0 - k / (max_lag + 1.0)
        var_hat += 2.0 * w * gk

    se = float(np.sqrt(max(1e-12, var_hat / max(1, n))))
    dm_stat = d_mean / se
    p_val = float(2.0 * (1.0 - norm.cdf(abs(dm_stat))))
    return {
        "dm_stat": dm_stat,
        "p_value": p_val,
        "rmse_a": float(np.sqrt(np.mean(ea**2))),
        "rmse_b": float(np.sqrt(np.mean(eb**2))),
    }


def _build_lag_matrices(Y: np.ndarray, lags: int) -> tuple[np.ndarray, np.ndarray]:
    """Construct design matrix X = [1, Y_{t-1}, ..., Y_{t-p}] and target Y_t."""
    t_len, k = Y.shape
    if t_len <= lags + 2:
        raise ValueError(f"Need more than {lags + 2} observations for VAR({lags})")
    rows_x = []
    for t in range(lags, t_len):
        lag_vec = np.concatenate([Y[t - l] for l in range(1, lags + 1)])
        rows_x.append(np.concatenate([[1.0], lag_vec]))
    X = np.asarray(rows_x, dtype=np.float64)
    Y_target = Y[lags:].astype(np.float64)
    return X, Y_target


class VARForecastResult(BaseModel):
    columns: list[str]
    horizon: int
    point_forecast: list[list[float]]  # (H, K)
    lower_90: list[list[float]]
    upper_90: list[list[float]]


class FrequentistVARModel:
    """Frequentist Vector Autoregression VAR(p) via statsmodels."""

    def __init__(self, lags: int = 2) -> None:
        self.name = f"var_{lags}"
        self.lags = lags
        self.columns: list[str] = []
        self._res: object | None = None
        self._history: np.ndarray | None = None

    def fit(self, Y: np.ndarray, columns: list[str]) -> FrequentistVARModel:
        from statsmodels.tsa.api import VAR

        arr = np.asarray(Y, dtype=np.float64)
        self.columns = list(columns)
        self._history = arr.copy()
        self._res = VAR(arr).fit(maxlags=self.lags, ic=None)
        return self

    def forecast(self, steps: int = 8) -> VARForecastResult:
        if self._res is None or self._history is None:
            raise RuntimeError("FrequentistVARModel must be fitted first.")
        mid, lo, hi = self._res.forecast_interval(  # type: ignore[attr-defined]
            self._history[-self.lags :], steps=steps, alpha=0.10
        )
        return VARForecastResult(
            columns=self.columns,
            horizon=steps,
            point_forecast=mid.tolist(),
            lower_90=lo.tolist(),
            upper_90=hi.tolist(),
        )


class BayesianVARModel:
    """Bayesian VAR(p) with conjugate Minnesota shrinkage prior and Monte Carlo predictive density."""

    def __init__(
        self,
        lags: int = 2,
        lambda1: float = 0.25,
        lambda2: float = 0.50,
        lambda3: float = 1.0,
        prior_own_lag1: float = 0.85,
        seed: int = 42,
    ) -> None:
        self.name = f"bvar_minnesota_{lags}"
        self.lags = lags
        self.lambda1 = lambda1  # overall tightness
        self.lambda2 = lambda2  # cross-variable shrinkage
        self.lambda3 = lambda3  # lag decay exponent
        self.prior_own_lag1 = prior_own_lag1
        self.seed = seed
        self.columns: list[str] = []
        self._B_post: np.ndarray | None = None
        self._Sigma_post: np.ndarray | None = None
        self._V_post_list: list[np.ndarray] = []
        self._history: np.ndarray | None = None

    def fit(self, Y: np.ndarray, columns: list[str]) -> BayesianVARModel:
        arr = np.asarray(Y, dtype=np.float64)
        self.columns = list(columns)
        self._history = arr.copy()
        X, Yt = _build_lag_matrices(arr, self.lags)
        n_obs, k = Yt.shape
        m = X.shape[1]  # 1 + k * p

        # Estimate univariate AR(1) residual scales sigma_i^2 for Minnesota scaling
        sigma2 = np.zeros(k, dtype=np.float64)
        for i in range(k):
            yi = arr[1:, i]
            xi = np.column_stack([np.ones(len(yi)), arr[:-1, i]])
            beta_ar, *_ = np.linalg.lstsq(xi, yi, rcond=None)
            resid = yi - xi @ beta_ar
            sigma2[i] = max(1e-6, float(np.var(resid)))

        B_post = np.zeros((m, k), dtype=np.float64)
        V_post_list: list[np.ndarray] = []
        residuals = np.zeros_like(Yt)

        XtX = X.T @ X
        for i in range(k):
            # Construct equation-specific Minnesota prior mean b0 and diagonal prior variance v0
            b0 = np.zeros(m, dtype=np.float64)
            v0 = np.zeros(m, dtype=np.float64)
            v0[0] = 100.0 * sigma2[i]  # diffuse intercept prior
            for lag in range(1, self.lags + 1):
                for j in range(k):
                    col_idx = 1 + (lag - 1) * k + j
                    if i == j:
                        if lag == 1:
                            b0[col_idx] = self.prior_own_lag1
                        v0[col_idx] = (self.lambda1 / (lag**self.lambda3)) ** 2
                    else:
                        v0[col_idx] = (
                            (self.lambda1 * self.lambda2 / (lag**self.lambda3)) ** 2
                            * (sigma2[i] / sigma2[j])
                        )

            V0_inv = np.diag(1.0 / np.maximum(1e-10, v0))
            V_post_inv = V0_inv + XtX / sigma2[i]
            V_post = np.linalg.inv(V_post_inv + 1e-9 * np.eye(m))
            b_post = V_post @ (V0_inv @ b0 + (X.T @ Yt[:, i]) / sigma2[i])
            B_post[:, i] = b_post
            V_post_list.append(V_post)
            residuals[:, i] = Yt[:, i] - X @ b_post

        # Regularized posterior innovation covariance
        dof = max(1, n_obs - m // 2)
        Sigma_post = (residuals.T @ residuals) / dof + 1e-6 * np.eye(k)

        self._B_post = B_post
        self._Sigma_post = Sigma_post
        self._V_post_list = V_post_list
        return self

    def forecast_draws(
        self,
        steps: int = 8,
        n_draws: int = 300,
        shock_step0: np.ndarray | None = None,
    ) -> np.ndarray:
        """Simulate posterior predictive density trajectories of shape (n_draws, steps, K)."""
        if self._B_post is None or self._Sigma_post is None or self._history is None:
            raise RuntimeError("BayesianVARModel must be fitted first.")
        rng = np.random.default_rng(self.seed)
        k = len(self.columns)
        m = self._B_post.shape[0]
        draws = np.zeros((n_draws, steps, k), dtype=np.float64)

        chol_sigma = np.linalg.cholesky(self._Sigma_post + 1e-8 * np.eye(k))
        chol_V = [np.linalg.cholesky(V + 1e-10 * np.eye(m)) for V in self._V_post_list]

        for s in range(n_draws):
            # Parameter uncertainty draw from posterior B | Y
            B_draw = np.zeros((m, k), dtype=np.float64)
            for i in range(k):
                B_draw[:, i] = self._B_post[:, i] + chol_V[i] @ rng.standard_normal(m)

            buf = list(self._history[-self.lags :])
            for h in range(steps):
                lag_vec = np.concatenate([buf[-l] for l in range(1, self.lags + 1)])
                x_h = np.concatenate([[1.0], lag_vec])
                eps = chol_sigma @ rng.standard_normal(k)
                y_next = x_h @ B_draw + eps
                if h == 0 and shock_step0 is not None:
                    y_next = y_next + np.asarray(shock_step0, dtype=np.float64)
                draws[s, h] = y_next
                buf.append(y_next)

        return draws

    def forecast(
        self,
        steps: int = 8,
        n_draws: int = 300,
        shock_step0: np.ndarray | None = None,
    ) -> VARForecastResult:
        draws = self.forecast_draws(steps=steps, n_draws=n_draws, shock_step0=shock_step0)
        mid = np.median(draws, axis=0)
        lo = np.quantile(draws, 0.05, axis=0)
        hi = np.quantile(draws, 0.95, axis=0)
        return VARForecastResult(
            columns=self.columns,
            horizon=steps,
            point_forecast=mid.tolist(),
            lower_90=lo.tolist(),
            upper_90=hi.tolist(),
        )
