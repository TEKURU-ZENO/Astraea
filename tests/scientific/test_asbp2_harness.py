"""CI & Scientific Verification Tests for ASBP-2 Benchmark Harness, Dependence-Aware Stats, and Clean-Tree Gates."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from astraea.config import AstraeaConfig
from astraea.reproducibility import DirtyRepositoryError, capture_reproducibility_manifest
from research.benchmarks.runtime import ASBP2BenchmarkRunner
from research.benchmarks.splits import (
    ImmutableSplitArtifact,
    chronological_split,
    elliptic_published_split,
    entity_disjoint_split,
    multi_window_chronological_splits,
    rolling_origin_splits,
)
from research.benchmarks.statistics import (
    benjamini_hochberg_correction,
    block_bootstrap_significance,
    cluster_bootstrap_significance,
    diebold_mariano_test,
    estimate_power_from_bootstrap,
    graph_connected_component_clusters,
    moving_block_bootstrap_ci,
    paired_permutation_test,
    synthesize_holm_bonferroni_from_artifacts,
)


def test_clean_tree_enforcement_refuses_dirty_repo(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "dirty.txt").write_text("uncommitted", encoding="utf-8")
    with pytest.raises(DirtyRepositoryError):
        capture_reproducibility_manifest(seed=42, config={"k": 1}, repo_root=tmp_path, require_clean_git=True)


def test_dependence_aware_bootstraps_and_power() -> None:
    rng = np.random.default_rng(7)
    n = 300
    y = rng.binomial(1, 0.25, size=n)
    score_a = np.clip(0.2 + 0.35 * y + rng.normal(0, 0.22, size=n), 0.01, 0.99)
    score_b = np.clip(0.15 + 0.55 * y + rng.normal(0, 0.18, size=n), 0.01, 0.99)
    brier_neg = lambda yt, yp: -float(np.mean((yt - yp) ** 2))

    ci_blk = moving_block_bootstrap_ci(y, score_b, brier_neg, block_length=10, n_bootstrap=200, seed=42)
    assert ci_blk.lower <= ci_blk.point_estimate <= ci_blk.upper

    sig_blk = block_bootstrap_significance(y, score_a, score_b, brier_neg, block_length=10, n_bootstrap=200, seed=42)
    assert sig_blk.delta_b_minus_a > 0.0
    assert sig_blk.p_value_two_sided < 0.05

    clusters = np.repeat(np.arange(30), 10)
    sig_cl = cluster_bootstrap_significance(y, score_a, score_b, clusters, brier_neg, n_bootstrap=200, seed=42)
    assert sig_cl.n_units == 30
    assert sig_cl.delta_b_minus_a > 0.0

    edge_index = np.array([[0, 1, 2, 10, 11], [1, 2, 0, 11, 12]])
    g_clusters = graph_connected_component_clusters(20, edge_index, time_steps=np.repeat([1, 2], 10))
    assert g_clusters[0] == g_clusters[1] == g_clusters[2]
    assert g_clusters[0] != g_clusters[10]

    pw = estimate_power_from_bootstrap(n_total=1000, n_positives=20, observed_delta=0.005, ci_lower=-0.04, ci_upper=0.05)
    assert pw.underpowered_warning is True
    assert pw.mde_at_target_power > 0.05


def test_diebold_mariano_permutation_and_multiple_testing() -> None:
    rng = np.random.default_rng(11)
    ea = rng.normal(0.0, 2.0, size=60)
    eb = rng.normal(0.0, 0.8, size=60)
    dm = diebold_mariano_test(ea, eb, horizon=4)
    assert dm.b_significantly_better is True
    assert dm.p_value_two_sided < 0.01

    obs, p_perm = paired_permutation_test(np.zeros(60), np.abs(ea), np.abs(eb), lambda _, s: -float(np.mean(s)), n_permutations=300, seed=42)
    assert obs > 0.0 and p_perm < 0.01

    bh = benjamini_hochberg_correction([0.001, 0.02, 0.40])
    assert bh[0] <= bh[1] <= bh[2] <= 1.0


def test_immutable_splits_and_runner_artifact_pipeline(tmp_path: Path) -> None:
    ts = np.arange(200, dtype=np.float64) * 100.0
    mw = multi_window_chronological_splits(ts, embargo_delta=100.0)
    assert len(mw) == 3

    es = entity_disjoint_split(np.repeat(np.arange(100), 2), y=np.tile([0, 1], 100), seed=42)
    assert es.entity_disjoint_verified

    gs = elliptic_published_split(np.repeat(np.arange(1, 50), 4), np.tile([0, 1, 0, 2], 49))
    assert gs.inductive_verified and np.sum(gs.post_shift_mask) > 0

    ro = rolling_origin_splits(n_obs=40, initial_train_size=20, horizon=4)
    assert len(ro) == 17 and ro[0].target_idx == 23

    split = chronological_split(ts, embargo_delta=100.0)
    art = ImmutableSplitArtifact.from_indices(
        split_id="unit_chrono_v1",
        dataset_id="unit_ds",
        protocol_type="chronological_oot",
        description="Unit test split",
        train_idx=split.train_idx,
        val_idx=split.val_idx,
        test_idx=split.test_idx,
        entity_disjoint_required=False,
        entity_disjoint_rationale="No entity IDs in unit fixture",
        embargo_delta=100.0,
    )
    cfg = AstraeaConfig(workspace_root=tmp_path)
    runner = ASBP2BenchmarkRunner(
        artifacts_root=tmp_path / "artifacts",
        cfg=cfg,
        require_clean_git=False,
        n_bootstrap=100,
    )
    runner.persist_split(art)
    rng = np.random.default_rng(42)
    y = rng.binomial(1, 0.3, size=len(split.test_idx))
    pa = np.clip(0.3 + 0.15 * y + rng.normal(0, 0.2, size=len(y)), 0.01, 0.99)
    pb = np.clip(0.2 + 0.50 * y + rng.normal(0, 0.15, size=len(y)), 0.01, 0.99)
    neg_brier = lambda yt, yp: -float(np.mean((yt - yp) ** 2))

    _, pred_a = runner.evaluate_and_record_model(
        engine_id="engine_01_fraud",
        experiment_id="unit_exp",
        dataset_id="unit_ds",
        dataset_path=None,
        is_synthetic=True,
        model_id="base_a",
        model_family="classical",
        model_config={"c": 1},
        split_artifact=art,
        y_true=y,
        y_pred=pa,
        primary_metric_name="neg_brier",
        primary_metric_fn=neg_brier,
        secondary_metrics={"neg_brier": neg_brier(y, pa)},
        resampling="block",
        block_length=5,
        seed=42,
    )
    _, pred_b = runner.evaluate_and_record_model(
        engine_id="engine_01_fraud",
        experiment_id="unit_exp",
        dataset_id="unit_ds",
        dataset_path=None,
        is_synthetic=True,
        model_id="cand_b",
        model_family="astraea",
        model_config={"c": 2},
        split_artifact=art,
        y_true=y,
        y_pred=pb,
        primary_metric_name="neg_brier",
        primary_metric_fn=neg_brier,
        secondary_metrics={"neg_brier": neg_brier(y, pb)},
        resampling="block",
        block_length=5,
        seed=42,
    )
    stat_art, stat_path = runner.compare_candidate_vs_baseline(
        test_id="unit_b_vs_a",
        engine_id="engine_01_fraud",
        dataset_id="unit_ds",
        split_id=art.split_id,
        baseline_model_id="base_a",
        candidate_model_id="cand_b",
        baseline_pred_artifact=pred_a,
        candidate_pred_artifact=pred_b,
        y_true=y,
        score_baseline=pa,
        score_candidate=pb,
        metric_name="neg_brier",
        metric_fn=neg_brier,
        resampling="block",
        block_length=5,
        seed=42,
    )
    assert stat_art.delta_b_minus_a > 0.0
    hb = synthesize_holm_bonferroni_from_artifacts([stat_path])
    assert hb["n_tests"] == 1
    assert hb["results"][0]["prediction_artifact_hash"] == pred_b.sha256
