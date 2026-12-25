"""Selective Intelligence & Risk-Coverage Evaluation (Engine 07 Abstention Policy)."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel

from astraea.interfaces import DecisionRecommendation


class RiskCoverageReport(BaseModel):
    aurc: float
    full_coverage_risk: float
    risk_at_80pct_coverage: float
    risk_at_50pct_coverage: float
    selective_risk_reduction_at_80pct: float


def compute_risk_coverage(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    uncertainty_score: np.ndarray,
    threshold: float = 0.5,
) -> RiskCoverageReport:
    """Compute Selective Prediction Risk-Coverage curve & AURC (lower = better uncertainty ranking).

    Sorts samples from lowest uncertainty (most confident) to highest uncertainty, and computes
    cumulative 0-1 classification risk as coverage sweeps from 10% to 100%.
    """
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    unc = np.asarray(uncertainty_score, dtype=np.float64)
    n = len(yt)
    if n < 5:
        raise ValueError("At least 5 samples required for risk-coverage computation.")

    preds = (yp >= threshold).astype(np.int64)
    errors = (preds != yt).astype(np.float64)
    order = np.argsort(unc, kind="mergesort")
    sorted_err = errors[order]

    cum_err = np.cumsum(sorted_err)
    counts = np.arange(1, n + 1, dtype=np.float64)
    risks = cum_err / counts
    coverages = counts / float(n)

    aurc = float(np.trapezoid(risks, coverages))
    r100 = float(risks[-1])
    idx80 = max(0, int(np.floor(0.80 * n)) - 1)
    idx50 = max(0, int(np.floor(0.50 * n)) - 1)
    r80 = float(risks[idx80])
    r50 = float(risks[idx50])
    reduction = (r100 - r80) / max(1e-9, r100)

    return RiskCoverageReport(
        aurc=aurc,
        full_coverage_risk=r100,
        risk_at_80pct_coverage=r80,
        risk_at_50pct_coverage=r50,
        selective_risk_reduction_at_80pct=float(reduction),
    )


def route_selective_decision(
    prob: float,
    epistemic_std: float,
    conformal_set_size: int,
    ood_shift_flag: bool = False,
    high_risk_threshold: float = 0.50,
    epistemic_abstain_threshold: float = 0.18,
    epistemic_review_threshold: float = 0.10,
) -> tuple[DecisionRecommendation, bool, str | None]:
    """Implements Engine 07's 5-outcome Selective Intelligence routing table."""
    if ood_shift_flag:
        return (
            DecisionRecommendation.FLAG_DISTRIBUTION_SHIFT,
            True,
            "Input flagged as out-of-distribution / distribution shift",
        )
    if epistemic_std >= epistemic_abstain_threshold or conformal_set_size == 0:
        return (
            DecisionRecommendation.ABSTAIN_INSUFFICIENT_EVIDENCE,
            True,
            f"Insufficient evidence (epistemic_std={epistemic_std:.3f}, set_size={conformal_set_size})",
        )
    if conformal_set_size == 2 or epistemic_std >= epistemic_review_threshold:
        return (
            DecisionRecommendation.HUMAN_REVIEW_REQUIRED,
            False,
            f"Ambiguous prediction set (set_size={conformal_set_size}, epistemic_std={epistemic_std:.3f})",
        )
    if prob >= high_risk_threshold:
        return DecisionRecommendation.PRIORITIZE_INVESTIGATION, False, None
    return DecisionRecommendation.MONITOR, False, None
