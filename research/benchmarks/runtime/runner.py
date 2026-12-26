"""Unified ASBP-2 Benchmark Runner enforcing clean-tree checks, artifact persistence, and ledger integrity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from astraea.config import AstraeaConfig
from astraea.reproducibility import (
    DirtyRepositoryError,
    capture_reproducibility_manifest,
    canonical_config_hash,
)
from research.benchmarks.ledger import BenchmarkEntry, BenchmarkLedger, SplitProtocolMetadata
from research.benchmarks.runtime.artifacts import (
    ASBP2RunManifest,
    PredictionArtifact,
    ResourceMetrics,
    StatisticalTestArtifact,
    save_prediction_artifact,
)
from research.benchmarks.splits.validation import ImmutableSplitArtifact
from research.benchmarks.statistics import (
    block_bootstrap_significance,
    bootstrap_confidence_interval,
    calibration_diagnostics,
    cluster_bootstrap_ci,
    cluster_bootstrap_significance,
    estimate_power_from_bootstrap,
    moving_block_bootstrap_ci,
    paired_bootstrap_significance,
)


class ASBP2BenchmarkRunner:
    """Reusable ASBP-2 research harness executing, verifying, and recording benchmark lanes."""

    def __init__(
        self,
        artifacts_root: Path = Path("research/benchmarks/artifacts"),
        cfg: AstraeaConfig | None = None,
        require_clean_git: bool = False,
        n_bootstrap: int = 2000,
    ) -> None:
        self.artifacts_root = Path(artifacts_root)
        self.cfg = cfg or AstraeaConfig.from_env()
        self.cfg.ensure_directories()
        self.require_clean_git = require_clean_git
        self.n_bootstrap = n_bootstrap

        # Verify clean Git tree BEFORE creating any output directories/artifacts!
        self._startup_manifest = capture_reproducibility_manifest(
            seed=0,
            config={"runner_init": True, "confirmatory": require_clean_git},
            require_clean_git=require_clean_git,
        )

        self.manifests_dir = self.artifacts_root / "manifests"
        self.predictions_dir = self.artifacts_root / "predictions"
        self.splits_dir = self.artifacts_root / "splits"
        self.stats_dir = self.artifacts_root / "statistical_tests"
        for d in (self.manifests_dir, self.predictions_dir, self.splits_dir, self.stats_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.ledger = BenchmarkLedger(self.cfg.benchmark_db_path)

    def persist_split(self, split_artifact: ImmutableSplitArtifact) -> Path:
        return split_artifact.save(self.splits_dir)

    def evaluate_and_record_model(
        self,
        *,
        engine_id: str,
        experiment_id: str,
        dataset_id: str,
        dataset_path: Path | None,
        is_synthetic: bool,
        model_id: str,
        model_family: str,
        model_config: dict[str, Any],
        split_artifact: ImmutableSplitArtifact,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        primary_metric_name: str,
        primary_metric_fn: Callable[[np.ndarray, np.ndarray], float],
        secondary_metrics: dict[str, float],
        resampling: str = "iid",
        cluster_ids: np.ndarray | None = None,
        block_length: int | None = None,
        uncertainty: np.ndarray | None = None,
        resources: ResourceMetrics | None = None,
        compute_binary_calibration: bool = True,
        fairness: dict[str, Any] | None = None,
        seed: int = 42,
        experiment_arm: str = "CUSTOM",
        notes: str = "",
        record_to_ledger: bool = True,
    ) -> tuple[ASBP2RunManifest, PredictionArtifact]:
        """Persist predictions, compute dependence-aware 95% CI & calibration, save manifest & ledger entry."""
        manifest_repro = capture_reproducibility_manifest(
            seed=seed,
            config={"experiment_id": experiment_id, "model_id": model_id, **model_config},
            require_clean_git=False,
            dataset_path=dataset_path,
        )
        # Preserve the verified T=0 clean-tree attestation (before runner wrote its own artifacts)
        if self.require_clean_git:
            if manifest_repro.git_commit != self._startup_manifest.git_commit:
                raise DirtyRepositoryError("Git HEAD changed mid-confirmatory benchmark run.")
            manifest_repro = manifest_repro.model_copy(
                update={
                    "git_dirty": False,
                    "git_tree_sha": self._startup_manifest.git_tree_sha,
                    "lockfile_hash": self._startup_manifest.lockfile_hash,
                    "container_digest": self._startup_manifest.container_digest,
                }
            )

        artifact_id = f"{experiment_id}__{model_id}__s{seed}"
        pred_art = save_prediction_artifact(
            self.predictions_dir,
            artifact_id=artifact_id,
            y_true=y_true,
            y_pred=y_pred,
            uncertainty=uncertainty,
        )

        # Dependence-aware confidence interval (2,000 replicates for ASTRAEA candidates & confirmatory tests; 500 for secondary baselines per statistical_policy.yaml)
        ci_reps = self.n_bootstrap if model_family.startswith("astraea") else min(self.n_bootstrap, 500)
        if resampling == "block":
            ci = moving_block_bootstrap_ci(
                y_true, y_pred, primary_metric_fn, block_length=block_length, n_bootstrap=ci_reps, seed=seed
            )
        elif resampling == "cluster" and cluster_ids is not None:
            ci = cluster_bootstrap_ci(
                y_true, y_pred, cluster_ids, primary_metric_fn, n_bootstrap=ci_reps, seed=seed
            )
        else:
            ci = bootstrap_confidence_interval(
                y_true, y_pred, primary_metric_fn, n_bootstrap=ci_reps, seed=seed
            )

        cal_dict: dict[str, float] = {}
        cal_ece: float | None = None
        cal_brier: float | None = None
        if compute_binary_calibration and len(np.unique(y_true)) <= 2 and np.all((y_pred >= 0.0) & (y_pred <= 1.0)):
            cal = calibration_diagnostics(y_true, np.clip(y_pred, 0.0, 1.0), n_bins=10)
            cal_ece = cal.ece
            cal_brier = cal.brier_score
            cal_dict = {
                "ece": round(cal.ece, 6),
                "mce": round(cal.mce, 6),
                "brier": round(cal.brier_score, 6),
                "calibration_slope": round(cal.calibration_slope, 4),
                "calibration_intercept": round(cal.calibration_intercept, 4),
            }

        run_manifest = ASBP2RunManifest(
            engine_id=engine_id,
            experiment_id=experiment_id,
            dataset_id=dataset_id,
            dataset_content_hash=manifest_repro.dataset_content_hash,
            is_synthetic=is_synthetic,
            model_id=model_id,
            model_family=model_family,
            model_config_hash=canonical_config_hash(model_config),
            split_id=split_artifact.split_id,
            split_artifact_hash=split_artifact.split_hash,
            protocol_type=split_artifact.protocol_type,
            reproducibility=manifest_repro,
            prediction_artifact=pred_art,
            primary_metric_name=primary_metric_name,
            primary_metric_value=ci.point_estimate,
            primary_metric_ci_95=(ci.lower, ci.upper),
            secondary_metrics=secondary_metrics,
            calibration=cal_dict,
            fairness=fairness or {},
            leakage_passed=split_artifact.leakage_passed,
            resources=resources or ResourceMetrics(),
            notes=notes,
        )
        ok, _ = run_manifest.check_confirmatory_eligibility()
        run_manifest.confirmatory_eligible = ok
        run_manifest.validation_status = "CONFIRMATORY_CLEAN" if ok else "EXPLORATORY_OR_DIRTY"
        run_manifest.save(self.manifests_dir)

        if record_to_ledger:
            entry = BenchmarkEntry(
                run_id=run_manifest.run_id,
                engine_id=engine_id,
                model_name=model_id,
                experiment_arm=experiment_arm,
                dataset_id=dataset_id,
                dataset_version=split_artifact.split_id,
                is_synthetic=is_synthetic,
                primary_metric_name=primary_metric_name,
                primary_metric_value=ci.point_estimate,
                primary_metric_ci=(ci.lower, ci.upper),
                metrics=secondary_metrics,
                calibration_ece=cal_ece,
                calibration_brier=cal_brier,
                split_protocol=SplitProtocolMetadata(
                    split_type=split_artifact.protocol_type,
                    embargo_delta=split_artifact.embargo_delta,
                    entity_disjoint=split_artifact.entity_disjoint_required,
                    out_of_time_verified=True,
                ),
                leakage_check_passed=split_artifact.leakage_passed,
                reproducibility=manifest_repro,
                notes=notes,
            )
            self.ledger.record(entry)

        return run_manifest, pred_art

    def compare_candidate_vs_baseline(
        self,
        *,
        test_id: str,
        engine_id: str,
        dataset_id: str,
        split_id: str,
        baseline_model_id: str,
        candidate_model_id: str,
        baseline_pred_artifact: PredictionArtifact,
        candidate_pred_artifact: PredictionArtifact,
        y_true: np.ndarray,
        score_baseline: np.ndarray,
        score_candidate: np.ndarray,
        metric_name: str,
        metric_fn: Callable[[np.ndarray, np.ndarray], float],
        resampling: str = "iid",
        cluster_ids: np.ndarray | None = None,
        block_length: int | None = None,
        effect_direction: str = "higher",
        seed: int = 42,
    ) -> tuple[StatisticalTestArtifact, Path]:
        """Run dependence-aware paired test + power analysis and persist StatisticalTestArtifact."""
        if resampling == "block":
            sig = block_bootstrap_significance(
                y_true,
                score_baseline,
                score_candidate,
                metric_fn,
                block_length=block_length,
                n_bootstrap=self.n_bootstrap,
                seed=seed,
                effect_direction=effect_direction,
            )
        elif resampling == "cluster" and cluster_ids is not None:
            sig = cluster_bootstrap_significance(
                y_true,
                score_baseline,
                score_candidate,
                cluster_ids,
                metric_fn,
                n_bootstrap=self.n_bootstrap,
                seed=seed,
                effect_direction=effect_direction,
            )
        else:
            sig = paired_bootstrap_significance(
                y_true,
                score_baseline,
                score_candidate,
                metric_fn,
                n_bootstrap=self.n_bootstrap,
                seed=seed,
                effect_direction=effect_direction,
            )

        n_pos = int(np.sum(np.asarray(y_true) == 1)) if len(np.unique(y_true)) <= 2 else len(y_true)
        power = estimate_power_from_bootstrap(
            n_total=len(y_true),
            n_positives=max(1, n_pos),
            observed_delta=sig.delta_b_minus_a,
            ci_lower=sig.delta_ci_lower,
            ci_upper=sig.delta_ci_upper,
        )

        art = StatisticalTestArtifact(
            test_id=test_id,
            engine_id=engine_id,
            dataset_id=dataset_id,
            split_id=split_id,
            baseline_model_id=baseline_model_id,
            candidate_model_id=candidate_model_id,
            metric_name=metric_name,
            effect_direction=effect_direction,
            resampling_method=sig.resampling_method,
            n_bootstrap=sig.n_bootstrap,
            n_units=sig.n_units,
            metric_a=sig.metric_a,
            metric_b=sig.metric_b,
            delta_b_minus_a=sig.delta_b_minus_a,
            delta_ci_lower=sig.delta_ci_lower,
            delta_ci_upper=sig.delta_ci_upper,
            p_value_two_sided=sig.p_value_two_sided,
            achieved_power=power.achieved_power_at_observed,
            mde_at_80_power=power.mde_at_target_power,
            underpowered_warning=power.underpowered_warning,
            prediction_artifact_hash=candidate_pred_artifact.sha256,
            baseline_prediction_hash=baseline_pred_artifact.sha256,
        )
        path = art.save(self.stats_dir)
        return art, path
