"""Cost-sensitive and ranking metrics for Engine 01 (Financial Fraud Intelligence)."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel
from sklearn.metrics import average_precision_score, roc_auc_score

from research.benchmarks.statistics import (
    CalibrationReport,
    ConfidenceInterval,
    bootstrap_confidence_interval,
    calibration_diagnostics,
)


def pr_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    if len(np.unique(yt)) < 2:
        return 0.0
    return float(average_precision_score(yt, ys))


def safe_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    if len(np.unique(yt)) < 2:
        return 0.5
    return float(roc_auc_score(yt, ys))


def recall_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    total_pos = int(np.sum(yt == 1))
    if total_pos == 0 or k <= 0:
        return 0.0
    top_k = np.argsort(-ys)[: min(k, len(ys))]
    return float(np.sum(yt[top_k] == 1) / total_pos)


def precision_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    eff_k = min(k, len(ys))
    if eff_k <= 0:
        return 0.0
    top_k = np.argsort(-ys)[:eff_k]
    return float(np.sum(yt[top_k] == 1) / eff_k)


def expected_financial_cost(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    amounts: np.ndarray,
    threshold: float = 0.5,
    fn_loss_fraction: float = 1.0,
    fp_investigation_cost: float = 25.0,
) -> float:
    """Compute asymmetric total financial cost: missed fraud amount + false-positive review cost."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    amts = np.asarray(amounts, dtype=np.float64)
    pred = (yp >= threshold).astype(np.int64)
    fn_cost = float(np.sum(((yt == 1) & (pred == 0)) * (fn_loss_fraction * amts)))
    fp_cost = float(np.sum((yt == 0) & (pred == 1)) * fp_investigation_cost)
    return fn_cost + fp_cost


def optimize_cost_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    amounts: np.ndarray,
    fn_loss_fraction: float = 1.0,
    fp_investigation_cost: float = 25.0,
) -> tuple[float, float]:
    """Select decision threshold on validation split minimizing asymmetric expected financial cost."""
    grid = np.linspace(0.02, 0.98, 49)
    best_t = 0.5
    best_cost = float("inf")
    for t in grid:
        c = expected_financial_cost(
            y_true, y_prob, amounts, threshold=float(t),
            fn_loss_fraction=fn_loss_fraction, fp_investigation_cost=fp_investigation_cost,
        )
        if c < best_cost:
            best_cost = c
            best_t = float(t)
    return best_t, best_cost


class FraudEvaluationReport(BaseModel):
    """Comprehensive scientific evaluation report for a fraud model on an OOT holdout split."""

    model_name: str
    pr_auc: float
    pr_auc_ci: ConfidenceInterval
    roc_auc: float
    recall_at_k: float
    precision_at_k: float
    k_alerts: int
    optimal_threshold: float
    total_financial_cost: float
    baseline_no_detection_cost: float
    cost_savings_ratio: float
    calibration: CalibrationReport


def evaluate_fraud_predictions(
    model_name: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    amounts: np.ndarray,
    threshold: float = 0.5,
    k_alerts: int = 50,
    fp_investigation_cost: float = 25.0,
    n_bootstrap: int = 300,
    seed: int = 42,
) -> FraudEvaluationReport:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    amts = np.asarray(amounts, dtype=np.float64)

    pr_ci = bootstrap_confidence_interval(
        yt, yp, pr_auc_score, n_bootstrap=n_bootstrap, seed=seed
    )
    cal = calibration_diagnostics(yt, yp, n_bins=10)
    total_cost = expected_financial_cost(
        yt, yp, amts, threshold=threshold, fp_investigation_cost=fp_investigation_cost
    )
    no_det_cost = float(np.sum((yt == 1) * amts))
    savings = (no_det_cost - total_cost) / max(1.0, no_det_cost)

    return FraudEvaluationReport(
        model_name=model_name,
        pr_auc=pr_ci.point_estimate,
        pr_auc_ci=pr_ci,
        roc_auc=safe_roc_auc(yt, yp),
        recall_at_k=recall_at_k(yt, yp, k_alerts),
        precision_at_k=precision_at_k(yt, yp, k_alerts),
        k_alerts=k_alerts,
        optimal_threshold=threshold,
        total_financial_cost=total_cost,
        baseline_no_detection_cost=no_det_cost,
        cost_savings_ratio=float(savings),
        calibration=cal,
    )
