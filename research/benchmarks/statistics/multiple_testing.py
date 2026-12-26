"""Multiple-testing correction, Diebold-Mariano forecast test, permutation tests, and artifact synthesis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
from pydantic import BaseModel
from scipy import stats


class DieboldMarianoResult(BaseModel):
    """Diebold-Mariano equal-predictive-accuracy test with Harvey-Leybourne-Newbold finite-sample adjustment."""

    dm_statistic: float
    p_value_two_sided: float
    mean_loss_diff_a_minus_b: float
    horizon: int
    n_observations: int
    b_significantly_better: bool


def holm_bonferroni_correction(p_values: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni confirmatory multiple-testing correction preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def benjamini_hochberg_correction(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR correction for clearly labelled exploratory analyses."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1], reverse=True)
    adjusted = [0.0] * m
    running_min = 1.0
    for rev_rank, (orig_idx, p) in enumerate(indexed):
        rank = m - rev_rank
        val = min(1.0, float(p) * m / rank)
        running_min = min(running_min, val)
        adjusted[orig_idx] = running_min
    return adjusted


def diebold_mariano_test(
    errors_a: np.ndarray,
    errors_b: np.ndarray,
    horizon: int = 1,
    power: int = 2,
) -> DieboldMarianoResult:
    """Two-sided Diebold-Mariano test with Newey-West HAC variance and HLN correction.

    Positive `mean_loss_diff_a_minus_b` means Model B has LOWER forecast loss than Baseline A.
    """
    ea = np.asarray(errors_a, dtype=np.float64)
    eb = np.asarray(errors_b, dtype=np.float64)
    if len(ea) != len(eb) or len(ea) < 4:
        raise ValueError("Forecast error arrays must have identical length >= 4.")
    d = np.abs(ea) ** power - np.abs(eb) ** power
    n = len(d)
    d_bar = float(np.mean(d))
    d_c = d - d_bar
    max_lag = max(0, horizon - 1)
    gamma0 = float(np.dot(d_c, d_c) / n)
    var_d = gamma0
    for lag in range(1, min(max_lag + 1, n - 1)):
        weight = 1.0 - lag / (max_lag + 1.0)
        gamma_l = float(np.dot(d_c[lag:], d_c[:-lag]) / n)
        var_d += 2.0 * weight * gamma_l
    se = float(np.sqrt(max(1e-12, var_d / n)))
    dm_raw = d_bar / se
    # Harvey-Leybourne-Newbold (1997) finite-sample adjustment
    hln_factor = float(np.sqrt(max(1e-6, (n + 1.0 - 2.0 * horizon + horizon * (horizon - 1.0) / n) / n)))
    dm_stat = dm_raw * hln_factor
    p_val = float(2.0 * stats.t.sf(abs(dm_stat), df=max(1, n - 1)))
    return DieboldMarianoResult(
        dm_statistic=float(dm_stat),
        p_value_two_sided=p_val,
        mean_loss_diff_a_minus_b=d_bar,
        horizon=horizon,
        n_observations=n,
        b_significantly_better=bool(p_val < 0.05 and d_bar > 0.0),
    )


def paired_permutation_test(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_permutations: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    """Exact sign-flip/swap paired permutation test returning (observed_delta, p_value_two_sided)."""
    yt = np.asarray(y_true)
    sa = np.asarray(score_a)
    sb = np.asarray(score_b)
    obs = float(metric_fn(yt, sb) - metric_fn(yt, sa))
    rng = np.random.default_rng(seed)
    n = len(yt)
    exceed = 0
    for _ in range(n_permutations):
        swap = rng.random(n) < 0.5
        pa = np.where(swap, sb, sa)
        pb = np.where(swap, sa, sb)
        diff = float(metric_fn(yt, pb) - metric_fn(yt, pa))
        if abs(diff) >= abs(obs) - 1e-12:
            exceed += 1
    return obs, float((exceed + 1.0) / (n_permutations + 1.0))


def synthesize_holm_bonferroni_from_artifacts(
    test_artifact_paths: list[Path],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Load saved statistical test JSON artifacts and compute Holm-Bonferroni without hardcoding p-values."""
    records: list[dict[str, Any]] = []
    for path in test_artifact_paths:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Missing required statistical test artifact: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        if "p_value_two_sided" not in data or data["p_value_two_sided"] is None:
            raise ValueError(f"Artifact {p} lacks a computed p_value_two_sided.")
        records.append({"artifact_path": p.as_posix(), **data})

    raw_ps = [float(r["p_value_two_sided"]) for r in records]
    adj_ps = holm_bonferroni_correction(raw_ps)
    bh_ps = benjamini_hochberg_correction(raw_ps)

    enriched = []
    for rec, adj, bh in zip(records, adj_ps, bh_ps):
        enriched.append(
            {
                "test_id": rec.get("test_id", Path(rec["artifact_path"]).stem),
                "engine_id": rec.get("engine_id"),
                "dataset_id": rec.get("dataset_id"),
                "metric": rec.get("metric_name"),
                "delta": rec.get("delta_b_minus_a"),
                "raw_p_value": round(float(rec["p_value_two_sided"]), 6),
                "holm_bonferroni_p": round(float(adj), 6),
                "benjamini_hochberg_q": round(float(bh), 6),
                "significant_confirmatory": bool(adj < alpha),
                "artifact_path": rec["artifact_path"],
                "prediction_artifact_hash": rec.get("prediction_artifact_hash"),
            }
        )
    return {
        "n_tests": len(enriched),
        "alpha": alpha,
        "correction": "holm_bonferroni",
        "results": enriched,
    }
