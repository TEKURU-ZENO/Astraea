"""Evaluation metrics for Engine 03 (Quantitative Credit Risk & Survival Analysis)."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel
from sklearn.metrics import roc_auc_score, roc_curve

from research.benchmarks.statistics import (
    CalibrationReport,
    ConfidenceInterval,
    bootstrap_confidence_interval,
    calibration_diagnostics,
)


def safe_credit_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    if len(np.unique(yt)) < 2:
        return 0.5
    return float(roc_auc_score(yt, yp))


def ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Kolmogorov-Smirnov maximum separation between default and non-default score CDFs."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    if len(np.unique(yt)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(yt, yp)
    return float(np.max(np.abs(tpr - fpr)))


def gini_coefficient(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return 2.0 * safe_credit_auc(y_true, y_prob) - 1.0


def gini_stability_metric(
    periods: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, float]:
    """Temporal credit stability metric (Home Credit Stability protocol):
    stability = mean(Gini_t) + 88.0 * min(0, slope) - 0.5 * std(residuals).
    """
    p_arr = np.asarray(periods)
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)

    uniq = sorted(np.unique(p_arr).tolist())
    ginis: list[float] = []
    valid_t: list[float] = []
    for idx, u in enumerate(uniq):
        m = p_arr == u
        if len(np.unique(yt[m])) < 2:
            continue
        ginis.append(gini_coefficient(yt[m], yp[m]))
        valid_t.append(float(idx))

    if len(ginis) < 2:
        mean_g = float(ginis[0]) if ginis else 0.0
        return {"mean_gini": mean_g, "slope": 0.0, "residual_std": 0.0, "stability_score": mean_g}

    x = np.asarray(valid_t, dtype=np.float64)
    g = np.asarray(ginis, dtype=np.float64)
    slope, intercept = np.polyfit(x, g, 1)
    resid = g - (slope * x + intercept)
    resid_std = float(np.std(resid))
    mean_g = float(np.mean(g))
    stability = mean_g + 88.0 * min(0.0, float(slope)) - 0.5 * resid_std
    return {
        "mean_gini": mean_g,
        "slope": float(slope),
        "residual_std": resid_std,
        "stability_score": float(stability),
    }


def concordance_index(
    durations: np.ndarray,
    events: np.ndarray,
    risk_scores: np.ndarray,
    max_pairs: int = 50_000,
    seed: int = 42,
) -> float:
    """Harrell's Concordance Index (C-index) for right-censored time-to-default survival models."""
    t = np.asarray(durations, dtype=np.float64)
    e = np.asarray(events, dtype=np.int64)
    r = np.asarray(risk_scores, dtype=np.float64)
    n = len(t)
    if n < 2:
        return 0.5

    # Exact for modest N, deterministic pair sampling for very large cohorts
    event_indices = np.where(e == 1)[0]
    if len(event_indices) == 0:
        return 0.5

    concordant = 0.0
    comparable = 0.0
    if len(event_indices) * n <= max_pairs:
        for i in event_indices:
            later = t > t[i]
            n_later = int(np.sum(later))
            if n_later == 0:
                continue
            comparable += n_later
            r_later = r[later]
            concordant += float(np.sum(r[i] > r_later)) + 0.5 * float(np.sum(r[i] == r_later))
    else:
        rng = np.random.default_rng(seed)
        samp_i = rng.choice(event_indices, size=max_pairs, replace=True)
        samp_j = rng.integers(0, n, size=max_pairs)
        valid = t[samp_j] > t[samp_i]
        si, sj = samp_i[valid], samp_j[valid]
        comparable = float(len(si))
        if comparable > 0:
            concordant = float(np.sum(r[si] > r[sj])) + 0.5 * float(np.sum(r[si] == r[sj]))

    return float(concordant / comparable) if comparable > 0 else 0.5


def time_dependent_brier_score(
    durations: np.ndarray,
    events: np.ndarray,
    predicted_survival_prob: np.ndarray,
    eval_time: float,
) -> float:
    """Time-dependent Brier score at horizon `eval_time` (accounting for censoring via Kaplan-Meier IPCW)."""
    t = np.asarray(durations, dtype=np.float64)
    e = np.asarray(events, dtype=np.int64)
    s_hat = np.clip(np.asarray(predicted_survival_prob, dtype=np.float64), 0.0, 1.0)

    # Estimate censoring survival function G(t) = P(C > t) via Kaplan-Meier on (1 - e)
    censor_event = 1 - (e > 0).astype(np.int64)
    order = np.argsort(t)
    t_sorted = t[order]
    c_sorted = censor_event[order]
    uniq_t = np.unique(t_sorted)
    g_vals: dict[float, float] = {}
    g_cur = 1.0
    n_total = len(t_sorted)
    for ut in uniq_t:
        at_risk = float(np.sum(t_sorted >= ut))
        cens_at = float(np.sum((t_sorted == ut) & (c_sorted == 1)))
        if at_risk > 0:
            g_cur *= max(1e-3, 1.0 - cens_at / at_risk)
        g_vals[float(ut)] = g_cur

    def _g_at(val: float) -> float:
        prior = [u for u in uniq_t if u <= val]
        return g_vals[float(prior[-1])] if prior else 1.0

    g_eval = max(0.05, _g_at(eval_time))
    scores: list[float] = []
    for i in range(n_total):
        if t[i] <= eval_time and e[i] == 1:
            w = 1.0 / max(0.05, _g_at(t[i]))
            scores.append(w * ((0.0 - s_hat[i]) ** 2))
        elif t[i] > eval_time:
            w = 1.0 / g_eval
            scores.append(w * ((1.0 - s_hat[i]) ** 2))
    return float(np.mean(scores)) if scores else 0.0


def regression_error_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    err = yp - yt
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mean_bias": float(np.mean(err)),
    }


class CreditEvaluationReport(BaseModel):
    model_name: str
    roc_auc: float
    roc_auc_ci: ConfidenceInterval
    gini: float
    ks_stat: float
    calibration: CalibrationReport


def evaluate_credit_pd(
    model_name: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> CreditEvaluationReport:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    auc_ci = bootstrap_confidence_interval(yt, yp, safe_credit_auc, n_bootstrap=n_bootstrap, seed=seed)
    cal = calibration_diagnostics(yt, yp, n_bins=10)
    return CreditEvaluationReport(
        model_name=model_name,
        roc_auc=auc_ci.point_estimate,
        roc_auc_ci=auc_ci,
        gini=2.0 * auc_ci.point_estimate - 1.0,
        ks_stat=ks_statistic(yt, yp),
        calibration=cal,
    )
