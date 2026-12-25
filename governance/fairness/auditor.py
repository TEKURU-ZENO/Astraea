"""Engine 10 — Fairness & Bias Auditor (Demographic Parity, Equalized Odds, Group Calibration)."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field

from research.benchmarks.statistics import calibration_diagnostics


class SubgroupFairnessMetrics(BaseModel):
    group_label: str
    n_samples: int
    positive_prediction_rate: float
    base_rate: float
    tpr: float
    fpr: float
    ece: float
    mean_predicted_prob: float


class FairnessAuditReport(BaseModel):
    attribute_name: str
    threshold: float
    demographic_parity_diff: float
    disparate_impact_ratio: float
    equalized_odds_diff: float
    max_group_calibration_gap: float
    passes_four_fifths_rule: bool
    passes_equalized_odds_10pct: bool
    subgroups: list[SubgroupFairnessMetrics] = Field(default_factory=list)


class FairnessAuditor:
    """Audits credit/fraud probability predictions across monitored demographic or segment groups."""

    def audit(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        group_labels: np.ndarray,
        attribute_name: str = "monitored_group",
        threshold: float = 0.5,
    ) -> FairnessAuditReport:
        yt = np.asarray(y_true, dtype=np.int64)
        yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
        gl = np.asarray(group_labels)
        pred = (yp >= threshold).astype(np.int64)

        subgroups: list[SubgroupFairnessMetrics] = []
        for g in sorted(np.unique(gl).tolist(), key=str):
            mask = gl == g
            n_g = int(np.sum(mask))
            if n_g < 10:
                continue
            yt_g = yt[mask]
            yp_g = yp[mask]
            pr_g = pred[mask]
            ppr = float(np.mean(pr_g == 1))
            base = float(np.mean(yt_g == 1))
            pos_mask = yt_g == 1
            neg_mask = yt_g == 0
            tpr = float(np.mean(pr_g[pos_mask] == 1)) if np.any(pos_mask) else 0.0
            fpr = float(np.mean(pr_g[neg_mask] == 1)) if np.any(neg_mask) else 0.0
            cal = calibration_diagnostics(yt_g, yp_g, n_bins=8)
            subgroups.append(
                SubgroupFairnessMetrics(
                    group_label=str(g),
                    n_samples=n_g,
                    positive_prediction_rate=round(ppr, 4),
                    base_rate=round(base, 4),
                    tpr=round(tpr, 4),
                    fpr=round(fpr, 4),
                    ece=round(cal.ece, 4),
                    mean_predicted_prob=round(float(np.mean(yp_g)), 4),
                )
            )

        if len(subgroups) < 2:
            return FairnessAuditReport(
                attribute_name=attribute_name,
                threshold=threshold,
                demographic_parity_diff=0.0,
                disparate_impact_ratio=1.0,
                equalized_odds_diff=0.0,
                max_group_calibration_gap=0.0,
                passes_four_fifths_rule=True,
                passes_equalized_odds_10pct=True,
                subgroups=subgroups,
            )

        pprs = [s.positive_prediction_rate for s in subgroups]
        tprs = [s.tpr for s in subgroups]
        fprs = [s.fpr for s in subgroups]
        cal_gaps = [abs(s.mean_predicted_prob - s.base_rate) for s in subgroups]

        dp_diff = max(pprs) - min(pprs)
        di_ratio = min(pprs) / max(1e-6, max(pprs)) if max(pprs) > 0 else 1.0
        eo_diff = max(max(tprs) - min(tprs), max(fprs) - min(fprs))
        max_cal = max(cal_gaps)

        return FairnessAuditReport(
            attribute_name=attribute_name,
            threshold=threshold,
            demographic_parity_diff=round(dp_diff, 4),
            disparate_impact_ratio=round(di_ratio, 4),
            equalized_odds_diff=round(eo_diff, 4),
            max_group_calibration_gap=round(max_cal, 4),
            passes_four_fifths_rule=bool(di_ratio >= 0.80),
            passes_equalized_odds_10pct=bool(eo_diff <= 0.10),
            subgroups=subgroups,
        )
