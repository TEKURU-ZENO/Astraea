"""Causal Estimators: Cross-Fitted Double ML, 2SLS Instrumental Variables, DiD, and Refutations."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold


class CausalEstimateReport(BaseModel):
    """Standardized causal effect estimate with mandatory identification & sensitivity diagnostics."""

    method: str
    treatment_name: str
    outcome_name: str
    estimate: float
    se: float
    ci_lower_95: float
    ci_upper_95: float
    p_value: float
    n_obs: int
    overlap_residual_r2: float | None = None
    robustness_value_rv: float | None = None
    placebo_estimate: float | None = None
    placebo_p_value: float | None = None
    refutation_passed: bool = True
    identification_assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def _cinelli_hazlett_rv(t_stat: float, dof: int) -> float:
    """Approximate Cinelli-Hazlett Robustness Value RV_{q=1}: minimum partial R^2 an unobserved
    confounder would need with BOTH treatment and outcome to reduce the point estimate to zero.
    """
    f2 = (t_stat**2) / max(1.0, float(dof))
    f = float(np.sqrt(max(0.0, f2)))
    rv = 0.5 * (np.sqrt(f**4 + 4.0 * f**2) - f**2)
    return float(np.clip(rv, 0.0, 1.0))


class DoubleMLEstimator:
    """Chernozhukov et al. (2018) Cross-Fitted Partially Linear Double Machine Learning (DML).

    Model:  Y = theta * A + g(X) + eps,   A = m(X) + eta
    Uses K-fold cross-fitting with flexible ML nuisance learners for E[Y|X] and E[A|X]
    and the Neyman-orthogonal partialling-out score.
    """

    def __init__(
        self,
        n_splits: int = 5,
        nuisance_learner: str = "gbdt",
        seed: int = 42,
    ) -> None:
        self.n_splits = n_splits
        self.nuisance_learner = nuisance_learner
        self.seed = seed

    def _make_learner(self) -> object:
        if self.nuisance_learner == "ridge":
            return Ridge(alpha=1.0)
        return HistGradientBoostingRegressor(
            max_iter=80, max_depth=4, learning_rate=0.06, l2_regularization=1.0, random_state=self.seed
        )

    def _fit_partialling_out(
        self,
        X: np.ndarray,
        A: np.ndarray,
        Y: np.ndarray,
    ) -> tuple[float, float, float, float]:
        n = len(Y)
        y_res = np.zeros(n, dtype=np.float64)
        a_res = np.zeros(n, dtype=np.float64)
        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)

        for tr_idx, te_idx in kf.split(X):
            m_y = self._make_learner()
            m_a = self._make_learner()
            m_y.fit(X[tr_idx], Y[tr_idx])  # type: ignore[attr-defined]
            m_a.fit(X[tr_idx], A[tr_idx])  # type: ignore[attr-defined]
            y_res[te_idx] = Y[te_idx] - m_y.predict(X[te_idx])  # type: ignore[attr-defined]
            a_res[te_idx] = A[te_idx] - m_a.predict(X[te_idx])  # type: ignore[attr-defined]

        denom = float(np.sum(a_res**2))
        if denom < 1e-12:
            raise ValueError("Zero residual treatment variation after conditioning on X (positivity violated).")
        theta = float(np.sum(a_res * y_res) / denom)
        psi = (y_res - theta * a_res) * a_res
        # Neyman-orthogonal sandwich variance
        j0 = float(np.mean(a_res**2))
        var_theta = float(np.mean(psi**2) / (j0**2 * n))
        se = float(np.sqrt(max(1e-12, var_theta)))

        # Treatment predictability R^2(A ~ X): high R^2 (>0.95) flags weak overlap/positivity
        a_var = max(1e-12, float(np.var(A)))
        r2_treat = float(np.clip(1.0 - np.var(a_res) / a_var, 0.0, 1.0))
        return theta, se, r2_treat, denom

    def estimate(
        self,
        X: np.ndarray,
        treatment: np.ndarray,
        outcome: np.ndarray,
        treatment_name: str = "treatment",
        outcome_name: str = "outcome",
        run_placebo: bool = True,
    ) -> CausalEstimateReport:
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr[:, None]
        A_arr = np.asarray(treatment, dtype=np.float64)
        Y_arr = np.asarray(outcome, dtype=np.float64)
        n = len(Y_arr)

        theta, se, r2_treat, _ = self._fit_partialling_out(X_arr, A_arr, Y_arr)
        z_stat = theta / se
        p_val = float(2.0 * (1.0 - norm.cdf(abs(z_stat))))
        rv = _cinelli_hazlett_rv(z_stat, dof=max(1, n - X_arr.shape[1] - 2))

        warnings: list[str] = []
        if r2_treat > 0.92:
            warnings.append(
                f"Weak positivity/overlap: covariates X explain {r2_treat:.1%} of treatment variance."
            )

        placebo_est: float | None = None
        placebo_p: float | None = None
        refutation_passed = True
        if run_placebo:
            rng = np.random.default_rng(self.seed + 999)
            a_perm = rng.permutation(A_arr)
            p_est, p_se, _, _ = self._fit_partialling_out(X_arr, a_perm, Y_arr)
            placebo_est = p_est
            placebo_p = float(2.0 * (1.0 - norm.cdf(abs(p_est / p_se))))
            # Placebo should not look strongly significant unless spurious leakage exists
            refutation_passed = bool(placebo_p > 0.01 or abs(p_est) < 0.25 * abs(theta))

        return CausalEstimateReport(
            method=f"DoubleML_PLR({self.nuisance_learner}, K={self.n_splits})",
            treatment_name=treatment_name,
            outcome_name=outcome_name,
            estimate=theta,
            se=se,
            ci_lower_95=theta - 1.96 * se,
            ci_upper_95=theta + 1.96 * se,
            p_value=p_val,
            n_obs=n,
            overlap_residual_r2=r2_treat,
            robustness_value_rv=rv,
            placebo_estimate=placebo_est,
            placebo_p_value=placebo_p,
            refutation_passed=refutation_passed,
            identification_assumptions=[
                "Conditional ignorability / unconfoundedness given X",
                "Positivity / residual treatment overlap given X",
                "SUTVA (no unmodeled cross-unit interference)",
            ],
            warnings=warnings,
        )


class InstrumentalVariables2SLS:
    """Two-Stage Least Squares (2SLS) estimator with first-stage weak-instrument F-statistic check."""

    def estimate(
        self,
        instrument: np.ndarray,
        treatment: np.ndarray,
        outcome: np.ndarray,
        controls: np.ndarray | None = None,
        treatment_name: str = "endogenous_treatment",
        outcome_name: str = "outcome",
    ) -> CausalEstimateReport:
        import statsmodels.api as sm

        Z = np.asarray(instrument, dtype=np.float64)
        if Z.ndim == 1:
            Z = Z[:, None]
        A = np.asarray(treatment, dtype=np.float64)
        Y = np.asarray(outcome, dtype=np.float64)
        n = len(Y)

        if controls is not None:
            C = np.asarray(controls, dtype=np.float64)
            if C.ndim == 1:
                C = C[:, None]
            W1 = sm.add_constant(np.hstack([Z, C]), has_constant="add")
            W0 = sm.add_constant(C, has_constant="add")
        else:
            C = None
            W1 = sm.add_constant(Z, has_constant="add")
            W0 = np.ones((n, 1), dtype=np.float64)

        # Stage 1: A ~ Z + C and exact partial F-statistic for excluded instrument(s)
        fs_full = sm.OLS(A, W1).fit()
        fs_restr = sm.OLS(A, W0).fit()
        q = Z.shape[1]
        rss_r, rss_u = float(fs_restr.ssr), float(fs_full.ssr)
        dof_u = max(1, n - W1.shape[1])
        f_stat = ((rss_r - rss_u) / q) / max(1e-12, rss_u / dof_u)
        A_hat = np.asarray(fs_full.fittedvalues, dtype=np.float64)

        # Stage 2 design: X_hat = [1, A_hat, C], actual X = [1, A, C]
        if C is not None:
            X_hat = sm.add_constant(np.hstack([A_hat[:, None], C]), has_constant="add")
            X_act = sm.add_constant(np.hstack([A[:, None], C]), has_constant="add")
        else:
            X_hat = sm.add_constant(A_hat[:, None], has_constant="add")
            X_act = sm.add_constant(A[:, None], has_constant="add")

        beta = np.linalg.lstsq(X_hat, Y, rcond=None)[0]
        # True 2SLS residuals MUST use actual X_act, NOT X_hat!
        resid = Y - X_act @ beta
        bread = np.linalg.inv(X_hat.T @ X_hat + 1e-10 * np.eye(X_hat.shape[1]))
        # HC1 heteroskedasticity-robust 2SLS sandwich covariance
        meat = (X_hat * resid[:, None]).T @ (X_hat * resid[:, None])
        scale = n / max(1, n - X_hat.shape[1])
        cov = scale * (bread @ meat @ bread)

        theta = float(beta[1])
        se = float(np.sqrt(max(1e-12, cov[1, 1])))
        z_stat = theta / se
        p_val = float(2.0 * (1.0 - norm.cdf(abs(z_stat))))

        warnings: list[str] = []
        if f_stat < 10.0:
            warnings.append(
                f"Weak instrument warning: first-stage F={f_stat:.2f} < 10 (Stock-Yogo rule of thumb)."
            )

        return CausalEstimateReport(
            method=f"IV_2SLS(first_stage_F={f_stat:.2f})",
            treatment_name=treatment_name,
            outcome_name=outcome_name,
            estimate=theta,
            se=se,
            ci_lower_95=theta - 1.96 * se,
            ci_upper_95=theta + 1.96 * se,
            p_value=p_val,
            n_obs=n,
            refutation_passed=bool(f_stat >= 10.0),
            identification_assumptions=[
                f"Instrument relevance (first-stage F = {f_stat:.2f})",
                "Exclusion restriction (instrument affects outcome ONLY through treatment)",
                "Instrument exogeneity (uncorrelated with outcome disturbance)",
            ],
            warnings=warnings,
        )


class DifferenceInDifferencesEstimator:
    """Difference-in-Differences (DiD) estimator with HC1 robust SEs & parallel-trends check."""

    def estimate(
        self,
        outcome: np.ndarray,
        treated_group: np.ndarray,
        post_period: np.ndarray,
        controls: np.ndarray | None = None,
        pre_time_index: np.ndarray | None = None,
        treatment_name: str = "policy_or_shock",
        outcome_name: str = "credit_outcome",
    ) -> CausalEstimateReport:
        import statsmodels.api as sm

        y = np.asarray(outcome, dtype=np.float64)
        tr = np.asarray(treated_group, dtype=np.float64)
        po = np.asarray(post_period, dtype=np.float64)
        inter = tr * po

        parts = [tr[:, None], po[:, None], inter[:, None]]
        if controls is not None:
            c = np.asarray(controls, dtype=np.float64)
            parts.append(c if c.ndim == 2 else c[:, None])
        X = sm.add_constant(np.hstack(parts), has_constant="add")
        res = sm.OLS(y, X).fit(cov_type="HC1")

        att = float(res.params[3])
        se = float(res.bse[3])
        p_val = float(res.pvalues[3])

        warnings: list[str] = []
        parallel_ok = True
        if pre_time_index is not None:
            pre_mask = po == 0
            if np.sum(pre_mask) >= 12:
                t_pre = np.asarray(pre_time_index[pre_mask], dtype=np.float64)
                tr_pre = tr[pre_mask]
                X_pre = sm.add_constant(
                    np.column_stack([tr_pre, t_pre, tr_pre * t_pre]), has_constant="add"
                )
                pre_res = sm.OLS(y[pre_mask], X_pre).fit(cov_type="HC1")
                pre_p = float(pre_res.pvalues[3])
                if pre_p < 0.05:
                    parallel_ok = False
                    warnings.append(
                        f"Pre-treatment parallel trends test rejected (interaction p={pre_p:.4f})."
                    )

        return CausalEstimateReport(
            method="DifferenceInDifferences(HC1)",
            treatment_name=treatment_name,
            outcome_name=outcome_name,
            estimate=att,
            se=se,
            ci_lower_95=att - 1.96 * se,
            ci_upper_95=att + 1.96 * se,
            p_value=p_val,
            n_obs=len(y),
            refutation_passed=parallel_ok,
            identification_assumptions=[
                "Parallel trends between treated and control groups absent intervention",
                "No anticipation effects prior to post_period",
                "No compositional shift across periods",
            ],
            warnings=warnings,
        )
