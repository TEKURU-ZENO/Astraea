"""Moving-block and stationary bootstrap for temporally autocorrelated financial streams."""

from __future__ import annotations

from typing import Callable

import numpy as np

from research.benchmarks.statistics.paired_bootstrap import (
    ConfidenceInterval,
    SignificanceTestResult,
)


def _sample_block_indices(
    n: int,
    block_length: int,
    rng: np.random.Generator,
    stationary: bool = False,
) -> np.ndarray:
    """Generate circular moving-block or Politis-Romano stationary bootstrap indices."""
    bl = max(1, min(int(block_length), n))
    if not stationary:
        n_blocks = int(np.ceil(n / bl))
        starts = rng.integers(0, n, size=n_blocks)
        offsets = np.arange(bl, dtype=np.int64)
        idx = (starts[:, None] + offsets[None, :]).ravel()[:n] % n
        return idx

    # Stationary geometric block lengths with mean bl
    p_restart = 1.0 / float(bl)
    idx = np.empty(n, dtype=np.int64)
    pos = int(rng.integers(0, n))
    for i in range(n):
        if i > 0 and rng.random() < p_restart:
            pos = int(rng.integers(0, n))
        else:
            pos = (pos + 1) % n
        idx[i] = pos
    return idx


def moving_block_bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    block_length: int | None = None,
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
    stationary: bool = False,
) -> ConfidenceInterval:
    """Compute a temporal block-bootstrap confidence interval preserving serial dependence."""
    yt = np.asarray(y_true)
    ys = np.asarray(y_score)
    n = len(yt)
    if n == 0 or len(ys) != n:
        raise ValueError("y_true and y_score must be non-empty arrays of identical length")
    bl = block_length or max(4, int(round(n ** (1.0 / 3.0))))

    point = float(metric_fn(yt, ys))
    rng = np.random.default_rng(seed)
    samples: list[float] = []
    for _ in range(n_bootstrap):
        idx = _sample_block_indices(n, bl, rng, stationary=stationary)
        try:
            val = float(metric_fn(yt[idx], ys[idx]))
            if np.isfinite(val):
                samples.append(val)
        except Exception:
            continue

    if not samples:
        raise ValueError("Block bootstrap produced no finite metric samples.")

    arr = np.asarray(samples, dtype=np.float64)
    return ConfidenceInterval(
        point_estimate=point,
        lower=float(np.quantile(arr, alpha / 2.0)),
        upper=float(np.quantile(arr, 1.0 - alpha / 2.0)),
        confidence_level=1.0 - alpha,
        n_bootstrap=len(samples),
        method=f"{'stationary' if stationary else 'moving'}_block_bootstrap(L={bl})",
    )


def block_bootstrap_significance(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    block_length: int | None = None,
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
    stationary: bool = False,
    effect_direction: str = "higher",
) -> SignificanceTestResult:
    """Paired moving-block / stationary bootstrap test for serially dependent time streams."""
    yt = np.asarray(y_true)
    sa = np.asarray(score_a)
    sb = np.asarray(score_b)
    n = len(yt)
    if n == 0 or len(sa) != n or len(sb) != n:
        raise ValueError("y_true, score_a, and score_b must be non-empty arrays of identical length")
    bl = block_length or max(4, int(round(n ** (1.0 / 3.0))))

    ma = float(metric_fn(yt, sa))
    mb = float(metric_fn(yt, sb))
    observed_delta = mb - ma

    rng = np.random.default_rng(seed)
    deltas: list[float] = []
    for _ in range(n_bootstrap):
        idx = _sample_block_indices(n, bl, rng, stationary=stationary)
        try:
            da = float(metric_fn(yt[idx], sa[idx]))
            db = float(metric_fn(yt[idx], sb[idx]))
            d = db - da
            if np.isfinite(d):
                deltas.append(d)
        except Exception:
            continue

    if not deltas:
        raise ValueError("Block bootstrap failed to produce finite delta samples.")

    arr = np.asarray(deltas, dtype=np.float64)
    centered = arr - np.mean(arr)
    p_val = float((np.sum(np.abs(centered) >= abs(observed_delta)) + 1.0) / (len(arr) + 1.0))

    return SignificanceTestResult(
        metric_a=ma,
        metric_b=mb,
        delta_b_minus_a=observed_delta,
        delta_ci_lower=float(np.quantile(arr, alpha / 2.0)),
        delta_ci_upper=float(np.quantile(arr, 1.0 - alpha / 2.0)),
        p_value_two_sided=p_val,
        n_bootstrap=len(arr),
        significant_at_05=p_val < 0.05,
        resampling_method=f"{'stationary' if stationary else 'moving'}_block_bootstrap(L={bl})",
        n_units=max(1, n // bl),
        effect_direction=effect_direction,
    )
