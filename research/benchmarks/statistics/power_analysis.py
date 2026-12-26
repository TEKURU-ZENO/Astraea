"""Analytical and simulation-based statistical power analysis for rare-event financial benchmarks."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel
from scipy import stats


class PowerAnalysisResult(BaseModel):
    """Statistical power and minimum detectable effect (MDE) diagnostic."""

    n_total: int
    n_positives: int
    prevalence: float
    alpha: float
    target_power: float
    observed_delta: float | None = None
    observed_se: float | None = None
    achieved_power_at_observed: float | None = None
    mde_at_target_power: float
    underpowered_warning: bool
    interpretation: str


def estimate_power_from_bootstrap(
    n_total: int,
    n_positives: int,
    observed_delta: float,
    ci_lower: float,
    ci_upper: float,
    alpha: float = 0.05,
    target_power: float = 0.80,
) -> PowerAnalysisResult:
    """Compute post-hoc MDE and power from bootstrap interval width (explicitly flagging underpowered tests)."""
    se = max(1e-9, abs(ci_upper - ci_lower) / (2.0 * 1.959963984540054))
    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(stats.norm.ppf(target_power))
    mde = float((z_alpha + z_beta) * se)

    noncentrality = abs(observed_delta) / se
    achieved_power = float(
        stats.norm.sf(z_alpha - noncentrality) + stats.norm.cdf(-z_alpha - noncentrality)
    )
    underpowered = achieved_power < target_power
    prevalence = float(n_positives) / max(1, n_total)
    interp = (
        f"Adequately powered (power={achieved_power:.2f} >= {target_power:.2f}, MDE={mde:.4f})."
        if not underpowered
        else (
            f"UNDERPOWERED (power={achieved_power:.2f} < {target_power:.2f}, n_pos={n_positives}, "
            f"MDE={mde:.4f} > |delta|={abs(observed_delta):.4f}): non-significance does NOT establish equivalence."
        )
    )
    return PowerAnalysisResult(
        n_total=int(n_total),
        n_positives=int(n_positives),
        prevalence=prevalence,
        alpha=alpha,
        target_power=target_power,
        observed_delta=float(observed_delta),
        observed_se=float(se),
        achieved_power_at_observed=achieved_power,
        mde_at_target_power=mde,
        underpowered_warning=underpowered,
        interpretation=interp,
    )


def simulate_rare_event_power(
    n_positives: int,
    baseline_pr_auc: float,
    mde_delta: float,
    n_simulations: int = 400,
    alpha: float = 0.05,
    seed: int = 42,
) -> float:
    """Monte Carlo power estimate for rare-event binary ranking delta with n_positives events."""
    rng = np.random.default_rng(seed)
    p0 = float(np.clip(baseline_pr_auc, 0.05, 0.95))
    p1 = float(np.clip(baseline_pr_auc + mde_delta, 0.05, 0.99))
    # Approximate sampling variance of PR-AUC scaling as p(1-p)/n_pos with paired correlation rho=0.75
    se_pair = np.sqrt(max(1e-8, (p0 * (1 - p0) + p1 * (1 - p1) - 1.5 * np.sqrt(p0 * (1 - p0) * p1 * (1 - p1))) / max(1, n_positives)))
    draws = rng.normal(loc=mde_delta, scale=se_pair, size=n_simulations)
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    return float(np.mean(np.abs(draws / se_pair) >= z_crit))
