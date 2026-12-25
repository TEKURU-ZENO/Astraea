"""Concept Drift (PSI, KS, Page-Hinkley) and Out-of-Distribution (Mahalanobis) Detectors."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


def population_stability_index(
    expected: np.ndarray,
    actual: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Population Stability Index (PSI): <0.10 stable, 0.10-0.25 moderate, >=0.25 severe drift."""
    exp = np.asarray(expected, dtype=np.float64)
    act = np.asarray(actual, dtype=np.float64)
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)
    exp_pct = np.maximum(1e-4, exp_counts / max(1, len(exp)))
    act_pct = np.maximum(1e-4, act_counts / max(1, len(act)))
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


class CovariateDriftReport(BaseModel):
    max_psi: float
    mean_psi: float
    drifted_feature_count: int
    total_features: int
    drift_severity: str
    top_drifted_features: dict[str, float] = Field(default_factory=dict)


class PageHinkleyReport(BaseModel):
    drift_detected: bool
    first_alarm_index: int | None
    max_statistic: float
    threshold: float


class ConceptDriftMonitor:
    """Monitors covariate shift (PSI + KS) and online concept drift (Page-Hinkley test)."""

    def __init__(self, psi_alert_threshold: float = 0.25) -> None:
        self.psi_alert_threshold = psi_alert_threshold

    def compare_distributions(
        self,
        X_ref: np.ndarray,
        X_cur: np.ndarray,
        feature_names: list[str] | None = None,
    ) -> CovariateDriftReport:
        xr = np.asarray(X_ref, dtype=np.float64)
        xc = np.asarray(X_cur, dtype=np.float64)
        d = xr.shape[1]
        names = feature_names or [f"f{i}" for i in range(d)]

        psis: dict[str, float] = {}
        drifted = 0
        for j in range(d):
            psi_j = population_stability_index(xr[:, j], xc[:, j])
            _, ks_p = ks_2samp(xr[:, j], xc[:, j])
            psis[names[j]] = round(psi_j, 4)
            if psi_j >= self.psi_alert_threshold or (psi_j >= 0.15 and ks_p < 0.001):
                drifted += 1

        vals = list(psis.values())
        max_psi = max(vals) if vals else 0.0
        mean_psi = float(np.mean(vals)) if vals else 0.0
        if max_psi >= 0.25:
            sev = "severe_shift"
        elif max_psi >= 0.10:
            sev = "moderate_shift"
        else:
            sev = "stable"

        top = dict(sorted(psis.items(), key=lambda kv: -kv[1])[:8])
        return CovariateDriftReport(
            max_psi=max_psi,
            mean_psi=round(mean_psi, 4),
            drifted_feature_count=drifted,
            total_features=d,
            drift_severity=sev,
            top_drifted_features=top,
        )

    @staticmethod
    def page_hinkley_detect(
        error_stream: np.ndarray,
        delta: float = 0.01,
        threshold: float = 15.0,
        min_samples: int = 30,
    ) -> PageHinkleyReport:
        """Online Page-Hinkley sequential change-point detector for upward drift in error/residuals."""
        errs = np.asarray(error_stream, dtype=np.float64)
        running_mean = 0.0
        cum_sum = 0.0
        min_cum = 0.0
        max_stat = 0.0
        first_alarm: int | None = None

        for t, e in enumerate(errs):
            running_mean += (e - running_mean) / float(t + 1)
            cum_sum += e - running_mean - delta
            min_cum = min(min_cum, cum_sum)
            ph_stat = cum_sum - min_cum
            max_stat = max(max_stat, ph_stat)
            if t >= min_samples and ph_stat > threshold and first_alarm is None:
                first_alarm = t

        return PageHinkleyReport(
            drift_detected=first_alarm is not None,
            first_alarm_index=first_alarm,
            max_statistic=round(max_stat, 4),
            threshold=threshold,
        )


class MahalanobisOODDetector:
    """Shrinkage-regularized Mahalanobis distance Out-of-Distribution (OOD) detector."""

    def __init__(self, shrinkage: float = 0.15, quantile_threshold: float = 0.97) -> None:
        self.shrinkage = shrinkage
        self.quantile_threshold = quantile_threshold
        self._scaler = StandardScaler()
        self._mean: np.ndarray | None = None
        self._precision: np.ndarray | None = None
        self.distance_threshold: float = float("inf")

    def fit(self, X_id: np.ndarray) -> MahalanobisOODDetector:
        Xs = np.clip(self._scaler.fit_transform(X_id), -10.0, 10.0)
        d = Xs.shape[1]
        self._mean = np.mean(Xs, axis=0)
        cov = np.cov(Xs, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]])
        # Ledoit-Wolf-style diagonal shrinkage ensures numerical invertibility in high dimensions
        diag_scale = float(np.trace(cov) / max(1, d))
        reg_cov = (1.0 - self.shrinkage) * cov + self.shrinkage * diag_scale * np.eye(d) + 1e-5 * np.eye(d)
        self._precision = np.linalg.inv(reg_cov)
        id_dists = self.score(X_id)
        self.distance_threshold = float(np.quantile(id_dists, self.quantile_threshold))
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """Compute Mahalanobis distance (higher = more OOD)."""
        if self._mean is None or self._precision is None:
            raise RuntimeError("MahalanobisOODDetector must be fitted first.")
        Xs = np.clip(self._scaler.transform(X), -10.0, 10.0)
        diff = Xs - self._mean[None, :]
        sq_dist = np.einsum("ij,jk,ik->i", diff, self._precision, diff)
        return np.sqrt(np.maximum(0.0, sq_dist))

    def is_ood(self, X: np.ndarray) -> np.ndarray:
        return self.score(X) > self.distance_threshold

    def evaluate_ood_auroc(self, X_id_test: np.ndarray, X_ood_test: np.ndarray) -> float:
        s_id = self.score(X_id_test)
        s_ood = self.score(X_ood_test)
        y = np.concatenate([np.zeros(len(s_id), dtype=np.int64), np.ones(len(s_ood), dtype=np.int64)])
        s = np.concatenate([s_id, s_ood])
        return float(roc_auc_score(y, s))
