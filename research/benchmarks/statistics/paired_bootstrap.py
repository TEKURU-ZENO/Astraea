"""Paired percentile bootstrap confidence intervals, significance tests, and calibration diagnostics."""

from __future__ import annotations

from typing import Callable

import numpy as np
from pydantic import BaseModel, Field


class ConfidenceInterval(BaseModel):
    """Bootstrap point estimate and confidence interval."""

    point_estimate: float
    lower: float
    upper: float
    confidence_level: float = 0.95
    n_bootstrap: int = 1000
    method: str = "paired_percentile"


class SignificanceTestResult(BaseModel):
    """Paired bootstrap significance test comparing candidate Model B against baseline Model A."""

    metric_a: float
    metric_b: float
    delta_b_minus_a: float
    delta_ci_lower: float
    delta_ci_upper: float
    p_value_two_sided: float
    n_bootstrap: int
    significant_at_05: bool
    resampling_method: str = "iid_paired_bootstrap"
    n_units: int = 0
    effect_direction: str = "higher"


class CalibrationReport(BaseModel):
    """Probability calibration quality metrics including Murphy Brier decomposition & slope/intercept."""

    brier_score: float
    brier_reliability: float
    brier_resolution: float
    brier_uncertainty: float
    ece: float
    mce: float
    calibration_slope: float = 1.0
    calibration_intercept: float = 0.0
    n_bins: int
    n_samples: int
    bin_stats: list[dict[str, float]] = Field(default_factory=list)


def bootstrap_confidence_interval(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> ConfidenceInterval:
    """Compute a deterministic percentile bootstrap confidence interval for any scalar metric."""
    yt = np.asarray(y_true)
    ys = np.asarray(y_score)
    if len(yt) != len(ys) or len(yt) == 0:
        raise ValueError("y_true and y_score must be non-empty arrays of identical length")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")

    point = float(metric_fn(yt, ys))
    rng = np.random.default_rng(seed)
    n = len(yt)
    samples: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        try:
            val = float(metric_fn(yt[idx], ys[idx]))
            if np.isfinite(val):
                samples.append(val)
        except Exception:
            continue

    if not samples:
        raise ValueError("All bootstrap resamples produced undefined/non-finite metric values.")

    arr = np.asarray(samples, dtype=np.float64)
    lower = float(np.quantile(arr, alpha / 2.0))
    upper = float(np.quantile(arr, 1.0 - alpha / 2.0))
    return ConfidenceInterval(
        point_estimate=point,
        lower=lower,
        upper=upper,
        confidence_level=1.0 - alpha,
        n_bootstrap=len(samples),
        method="iid_percentile_bootstrap",
    )


def paired_bootstrap_significance(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
    effect_direction: str = "higher",
) -> SignificanceTestResult:
    """Paired bootstrap test of H0: metric(B) - metric(A) == 0 on identical test samples."""
    yt = np.asarray(y_true)
    sa = np.asarray(score_a)
    sb = np.asarray(score_b)
    if not (len(yt) == len(sa) == len(sb)) or len(yt) == 0:
        raise ValueError("y_true, score_a, and score_b must be non-empty arrays of identical length")

    ma = float(metric_fn(yt, sa))
    mb = float(metric_fn(yt, sb))
    observed_delta = mb - ma

    rng = np.random.default_rng(seed)
    n = len(yt)
    deltas: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        try:
            da = float(metric_fn(yt[idx], sa[idx]))
            db = float(metric_fn(yt[idx], sb[idx]))
            d = db - da
            if np.isfinite(d):
                deltas.append(d)
        except Exception:
            continue

    if not deltas:
        raise ValueError("Paired bootstrap failed to produce finite delta samples.")

    arr = np.asarray(deltas, dtype=np.float64)
    lower = float(np.quantile(arr, alpha / 2.0))
    upper = float(np.quantile(arr, 1.0 - alpha / 2.0))

    centered = arr - np.mean(arr)
    p_val = float((np.sum(np.abs(centered) >= abs(observed_delta)) + 1.0) / (len(arr) + 1.0))

    return SignificanceTestResult(
        metric_a=ma,
        metric_b=mb,
        delta_b_minus_a=observed_delta,
        delta_ci_lower=lower,
        delta_ci_upper=upper,
        p_value_two_sided=p_val,
        n_bootstrap=len(arr),
        significant_at_05=p_val < 0.05,
        resampling_method="iid_paired_bootstrap",
        n_units=n,
        effect_direction=effect_direction,
    )


def calibration_diagnostics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> CalibrationReport:
    """Compute ECE, MCE, Brier score, Murphy decomposition, and logistic calibration slope/intercept."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_prob, dtype=np.float64)
    if len(yt) != len(yp) or len(yt) == 0:
        raise ValueError("y_true and y_prob must be non-empty arrays of identical length")
    if np.any((yp < 0.0) | (yp > 1.0)):
        raise ValueError("y_prob values must lie in [0, 1]")
    if n_bins < 2:
        raise ValueError("n_bins must be >= 2")

    n = len(yt)
    base_rate = float(np.mean(yt))
    brier = float(np.mean((yp - yt) ** 2))
    uncertainty = base_rate * (1.0 - base_rate)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    reliability = 0.0
    resolution = 0.0
    bin_stats: list[dict[str, float]] = []

    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (yp >= lo) & (yp <= hi) if i == n_bins - 1 else (yp >= lo) & (yp < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        weight = count / n
        mean_pred = float(np.mean(yp[mask]))
        emp_rate = float(np.mean(yt[mask]))
        gap = abs(mean_pred - emp_rate)
        ece += weight * gap
        mce = max(mce, gap)
        reliability += weight * ((mean_pred - emp_rate) ** 2)
        resolution += weight * ((emp_rate - base_rate) ** 2)
        bin_stats.append(
            {
                "bin_lower": float(lo),
                "bin_upper": float(hi),
                "count": float(count),
                "mean_predicted": mean_pred,
                "empirical_rate": emp_rate,
                "abs_gap": gap,
            }
        )

    # Cox logistic calibration slope & intercept: logit(p) -> y
    cal_slope, cal_intercept = 1.0, 0.0
    if len(np.unique(yt)) == 2 and n >= 20:
        try:
            from sklearn.linear_model import LogisticRegression

            clipped = np.clip(yp, 1e-6, 1.0 - 1e-6)
            logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
            lr = LogisticRegression(C=1e4, max_iter=200)
            lr.fit(logits, yt.astype(int))
            cal_slope = float(lr.coef_[0, 0])
            cal_intercept = float(lr.intercept_[0])
        except Exception:
            pass

    return CalibrationReport(
        brier_score=brier,
        brier_reliability=float(reliability),
        brier_resolution=float(resolution),
        brier_uncertainty=float(uncertainty),
        ece=float(ece),
        mce=float(mce),
        calibration_slope=cal_slope,
        calibration_intercept=cal_intercept,
        n_bins=n_bins,
        n_samples=n,
        bin_stats=bin_stats,
    )
