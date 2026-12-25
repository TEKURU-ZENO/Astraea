"""Scientific tests for chronological splits, anti-leakage controls, bootstrap CIs, and calibration."""

from __future__ import annotations

import numpy as np
import pytest

from research.benchmarks.splits import (
    LeakageError,
    chronological_split,
    validate_point_in_time,
    validate_split_integrity,
)
from research.benchmarks.statistics import (
    bootstrap_confidence_interval,
    calibration_diagnostics,
    holm_bonferroni_correction,
    paired_bootstrap_significance,
)


@pytest.mark.scientific
def test_chronological_split_with_embargo_enforces_gaps() -> None:
    timestamps = np.arange(0, 1000, dtype=np.float64)
    result = chronological_split(timestamps, train_ratio=0.6, val_ratio=0.2, embargo_delta=25.0)

    assert result.leakage_report.passed is True
    assert result.leakage_report.chronological_ok is True
    assert result.leakage_report.embargo_ok is True
    assert result.dropped_embargo_count > 0
    assert (result.leakage_report.val_min_ts - result.leakage_report.train_max_ts) >= 25.0
    assert (result.leakage_report.test_min_ts - result.leakage_report.val_max_ts) >= 25.0


@pytest.mark.scientific
def test_entity_disjoint_split_prevents_entity_leakage() -> None:
    n = 300
    timestamps = np.arange(n, dtype=np.float64)
    # 100 entities appearing early, middle, and late with some overlap
    entity_ids = np.array([f"ent_{i // 3}" for i in range(n)])
    # Inject deliberate cross-split repeated entities
    entity_ids[200:210] = "ent_0"
    entity_ids[260:270] = "ent_5"

    result = chronological_split(
        timestamps=timestamps,
        train_ratio=0.6,
        val_ratio=0.2,
        embargo_delta=5.0,
        entity_ids=entity_ids,
        enforce_entity_disjoint=True,
    )
    assert result.leakage_report.passed is True
    assert result.leakage_report.entity_disjoint_ok is True
    assert result.dropped_entity_overlap_count >= 20

    tr_e = set(entity_ids[result.train_idx])
    va_e = set(entity_ids[result.val_idx])
    te_e = set(entity_ids[result.test_idx])
    assert tr_e.isdisjoint(va_e)
    assert tr_e.isdisjoint(te_e)
    assert va_e.isdisjoint(te_e)


@pytest.mark.scientific
def test_validate_split_integrity_rejects_random_shuffle_and_entity_overlap() -> None:
    timestamps = np.arange(100, dtype=np.float64)
    # Random / out-of-order split should fail chronological check
    with pytest.raises(LeakageError):
        validate_split_integrity(
            timestamps=timestamps,
            train_idx=[0, 10, 50, 90],
            val_idx=[20, 40, 60],
            test_idx=[30, 70, 95],
        )

    # Chronological but overlapping entity should fail when entity disjointness is required
    entities = np.array(["A"] * 100)
    with pytest.raises(LeakageError):
        validate_split_integrity(
            timestamps=timestamps,
            train_idx=np.arange(0, 60),
            val_idx=np.arange(60, 80),
            test_idx=np.arange(80, 100),
            entity_ids=entities,
            require_entity_disjoint=True,
        )


@pytest.mark.scientific
def test_point_in_time_lookahead_detection() -> None:
    event_ts = np.array([10.0, 20.0, 30.0, 40.0])
    valid_feat_ts = np.array([9.0, 20.0, 25.0, 39.5])
    leaked_feat_ts = np.array([9.0, 21.0, 25.0, 45.0])

    ok, bad = validate_point_in_time(valid_feat_ts, event_ts)
    assert ok is True
    assert bad == []

    with pytest.raises(LeakageError):
        validate_point_in_time(leaked_feat_ts, event_ts)


@pytest.mark.scientific
def test_bootstrap_ci_and_paired_significance() -> None:
    rng = np.random.default_rng(7)
    y_true = rng.integers(0, 2, size=400)
    # Model A: noisy; Model B: substantially better
    score_a = np.clip(0.5 + 0.1 * (y_true - 0.5) + rng.normal(0, 0.25, size=400), 0.0, 1.0)
    score_b = np.clip(0.5 + 0.7 * (y_true - 0.5) + rng.normal(0, 0.15, size=400), 0.0, 1.0)

    def neg_brier(yt: np.ndarray, ys: np.ndarray) -> float:
        return -float(np.mean((ys - yt) ** 2))

    ci = bootstrap_confidence_interval(y_true, score_b, neg_brier, n_bootstrap=400, seed=42)
    assert ci.lower <= ci.point_estimate <= ci.upper

    sig = paired_bootstrap_significance(
        y_true, score_a, score_b, neg_brier, n_bootstrap=500, seed=42
    )
    assert sig.delta_b_minus_a > 0.0
    assert sig.significant_at_05 is True
    assert sig.p_value_two_sided < 0.01

    # Identical models must not show significance
    sig_same = paired_bootstrap_significance(
        y_true, score_b, score_b, neg_brier, n_bootstrap=200, seed=42
    )
    assert sig_same.delta_b_minus_a == 0.0
    assert sig_same.significant_at_05 is False


@pytest.mark.scientific
def test_holm_bonferroni_and_calibration_diagnostics() -> None:
    adjusted = holm_bonferroni_correction([0.01, 0.04, 0.03, 0.20])
    assert pytest.approx(adjusted, rel=1e-6) == [0.04, 0.09, 0.09, 0.20]

    # Perfectly calibrated discrete predictions (probabilities equal empirical rates in bins)
    y_prob = np.array([0.2] * 50 + [0.8] * 50)
    y_true = np.array([1] * 10 + [0] * 40 + [1] * 40 + [0] * 10)
    cal = calibration_diagnostics(y_true, y_prob, n_bins=10)
    assert cal.ece == pytest.approx(0.0, abs=1e-9)
    assert cal.brier_reliability == pytest.approx(0.0, abs=1e-9)
    # Exact Murphy identity holds when predictions are constant within each bin:
    assert cal.brier_score == pytest.approx(
        cal.brier_reliability - cal.brier_resolution + cal.brier_uncertainty,
        abs=1e-9,
    )
