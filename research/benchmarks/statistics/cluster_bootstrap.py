"""Entity-cluster and graph-neighborhood/timestep cluster bootstrap for dependent financial data."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

from research.benchmarks.statistics.paired_bootstrap import (
    ConfidenceInterval,
    SignificanceTestResult,
)


def _build_cluster_groups(cluster_ids: Sequence[Any]) -> list[np.ndarray]:
    arr = np.asarray(cluster_ids)
    uniq, inv = np.unique(arr, return_inverse=True)
    order = np.argsort(inv, kind="mergesort")
    counts = np.bincount(inv)
    splits = np.cumsum(counts)[:-1]
    return [g for g in np.split(order, splits) if len(g) > 0]


def cluster_bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    cluster_ids: Sequence[Any],
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
    method_label: str = "entity_cluster_bootstrap",
) -> ConfidenceInterval:
    """Resample entire entity/account/graph clusters with replacement."""
    yt = np.asarray(y_true)
    ys = np.asarray(y_score)
    groups = _build_cluster_groups(cluster_ids)
    n_clusters = len(groups)
    if n_clusters < 2:
        raise ValueError("Cluster bootstrap requires at least 2 distinct clusters.")

    point = float(metric_fn(yt, ys))
    rng = np.random.default_rng(seed)
    samples: list[float] = []
    for _ in range(n_bootstrap):
        chosen = rng.integers(0, n_clusters, size=n_clusters)
        idx = np.concatenate([groups[c] for c in chosen])
        try:
            val = float(metric_fn(yt[idx], ys[idx]))
            if np.isfinite(val):
                samples.append(val)
        except Exception:
            continue

    if not samples:
        raise ValueError("Cluster bootstrap produced no finite samples.")

    arr = np.asarray(samples, dtype=np.float64)
    return ConfidenceInterval(
        point_estimate=point,
        lower=float(np.quantile(arr, alpha / 2.0)),
        upper=float(np.quantile(arr, 1.0 - alpha / 2.0)),
        confidence_level=1.0 - alpha,
        n_bootstrap=len(samples),
        method=f"{method_label}(K={n_clusters})",
    )


def cluster_bootstrap_significance(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    cluster_ids: Sequence[Any],
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
    method_label: str = "entity_cluster_bootstrap",
    effect_direction: str = "higher",
) -> SignificanceTestResult:
    """Paired cluster bootstrap test for correlated borrowers, accounts, or graph neighborhoods."""
    yt = np.asarray(y_true)
    sa = np.asarray(score_a)
    sb = np.asarray(score_b)
    groups = _build_cluster_groups(cluster_ids)
    n_clusters = len(groups)
    if n_clusters < 2:
        raise ValueError("Cluster bootstrap requires at least 2 distinct clusters.")

    ma = float(metric_fn(yt, sa))
    mb = float(metric_fn(yt, sb))
    observed_delta = mb - ma

    rng = np.random.default_rng(seed)
    deltas: list[float] = []
    for _ in range(n_bootstrap):
        chosen = rng.integers(0, n_clusters, size=n_clusters)
        idx = np.concatenate([groups[c] for c in chosen])
        try:
            da = float(metric_fn(yt[idx], sa[idx]))
            db = float(metric_fn(yt[idx], sb[idx]))
            d = db - da
            if np.isfinite(d):
                deltas.append(d)
        except Exception:
            continue

    if not deltas:
        raise ValueError("Cluster bootstrap failed to produce finite delta samples.")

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
        resampling_method=f"{method_label}(K={n_clusters})",
        n_units=n_clusters,
        effect_direction=effect_direction,
    )


def graph_connected_component_clusters(
    n_nodes: int,
    edge_index: np.ndarray,
    time_steps: np.ndarray | None = None,
) -> np.ndarray:
    """Assign each node to its (timestep, connected_component) cluster ID for graph-aware resampling."""
    parent = np.arange(n_nodes, dtype=np.int64)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    if edge_index.size > 0:
        src = edge_index[0]
        dst = edge_index[1]
        for u, v in zip(src.tolist(), dst.tolist()):
            if time_steps is not None and time_steps[u] != time_steps[v]:
                continue
            ru, rv = _find(u), _find(v)
            if ru != rv:
                parent[rv] = ru

    roots = np.array([_find(i) for i in range(n_nodes)], dtype=np.int64)
    if time_steps is not None:
        return np.array([f"t{int(t)}_c{int(r)}" for t, r in zip(time_steps, roots)], dtype=object)
    return roots
