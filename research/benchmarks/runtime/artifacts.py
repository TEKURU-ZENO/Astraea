"""ASBP-2 Immutable Artifacts: Run Manifests, Prediction Store, Statistical Test Artifacts & Resource Tracking."""

from __future__ import annotations

import hashlib
import json
import time
import tracemalloc
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from pydantic import BaseModel, Field

from astraea.reproducibility import ReproducibilityManifest, sha256_path


class ResourceMetrics(BaseModel):
    """Measured compute, latency, throughput, and memory footprint for a benchmark run."""

    train_wall_seconds: float = 0.0
    infer_wall_seconds: float = 0.0
    peak_memory_mb: float = 0.0
    infer_throughput_rows_per_sec: float = 0.0


@contextmanager
def track_resources(n_infer_rows: int = 0) -> Iterator[dict[str, float]]:
    """Track wall-clock duration and peak Python memory allocation."""
    stats: dict[str, float] = {"wall_seconds": 0.0, "peak_memory_mb": 0.0, "throughput": 0.0}
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()
    t0 = time.perf_counter()
    try:
        yield stats
    finally:
        dt = max(1e-6, time.perf_counter() - t0)
        _, peak = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        stats["wall_seconds"] = round(dt, 4)
        stats["peak_memory_mb"] = round(peak / (1024.0 * 1024.0), 3)
        if n_infer_rows > 0:
            stats["throughput"] = round(n_infer_rows / dt, 1)


class PredictionArtifact(BaseModel):
    """Reference to a persisted, SHA-256 verified prediction array (.npz)."""

    artifact_id: str
    path: str
    sha256: str
    n_samples: int
    has_uncertainty: bool = False


def save_prediction_artifact(
    output_dir: Path,
    artifact_id: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    uncertainty: np.ndarray | None = None,
    extra: dict[str, np.ndarray] | None = None,
) -> PredictionArtifact:
    """Persist test labels and model predictions to compressed .npz and compute SHA-256."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{artifact_id}.npz"
    payload: dict[str, np.ndarray] = {
        "y_true": np.asarray(y_true),
        "y_pred": np.asarray(y_pred),
    }
    if uncertainty is not None:
        payload["uncertainty"] = np.asarray(uncertainty)
    if extra:
        for k, v in extra.items():
            payload[k] = np.asarray(v)
    np.savez_compressed(path, **payload)
    digest = sha256_path(path) or hashlib.sha256(path.read_bytes()).hexdigest()
    return PredictionArtifact(
        artifact_id=artifact_id,
        path=path.as_posix(),
        sha256=digest,
        n_samples=int(len(y_true)),
        has_uncertainty=uncertainty is not None,
    )


class StatisticalTestArtifact(BaseModel):
    """Persisted, auditable statistical comparison between Candidate B and Baseline A."""

    test_id: str
    engine_id: str
    dataset_id: str
    split_id: str
    baseline_model_id: str
    candidate_model_id: str
    metric_name: str
    effect_direction: str = "higher"
    resampling_method: str
    n_bootstrap: int
    n_units: int
    metric_a: float
    metric_b: float
    delta_b_minus_a: float
    delta_ci_lower: float
    delta_ci_upper: float
    p_value_two_sided: float
    holm_bonferroni_p: float | None = None
    achieved_power: float | None = None
    mde_at_80_power: float | None = None
    underpowered_warning: bool = False
    prediction_artifact_hash: str
    baseline_prediction_hash: str
    computed_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def save(self, output_dir: Path) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"{self.test_id}.json"
        path.write_text(json.dumps(self.model_dump(mode="json"), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path


class ASBP2RunManifest(BaseModel):
    """Complete Section 6 ASBP-2 run record linking code, data, split, predictions, stats, and resources."""

    run_id: str = Field(default_factory=lambda: f"asbp2_{uuid.uuid4().hex[:12]}")
    recorded_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    engine_id: str
    experiment_id: str
    dataset_id: str
    dataset_content_hash: str | None = None
    is_synthetic: bool
    model_id: str
    model_family: str
    model_config_hash: str
    baseline_id: str | None = None
    split_id: str
    split_artifact_hash: str
    protocol_type: str
    reproducibility: ReproducibilityManifest
    prediction_artifact: PredictionArtifact | None = None
    statistical_test_artifact_path: str | None = None
    primary_metric_name: str
    primary_metric_value: float
    primary_metric_ci_95: tuple[float, float] | None = None
    secondary_metrics: dict[str, float] = Field(default_factory=dict)
    raw_p_value: float | None = None
    adjusted_p_value: float | None = None
    power_info: dict[str, Any] = Field(default_factory=dict)
    calibration: dict[str, float] = Field(default_factory=dict)
    fairness: dict[str, Any] = Field(default_factory=dict)
    leakage_passed: bool = True
    resources: ResourceMetrics = Field(default_factory=ResourceMetrics)
    evidence_level: str = "UNGRADED"
    confirmatory_eligible: bool = False
    validation_status: str = "RECORDED"
    notes: str = ""

    def check_confirmatory_eligibility(self) -> tuple[bool, list[str]]:
        """Enforce ASBP-2 rule: no run qualifies for confirmatory leaderboard with missing artifacts or dirty Git."""
        reasons: list[str] = []
        if self.reproducibility.git_dirty is not False:
            reasons.append("git_dirty is not False")
        if not self.reproducibility.git_tree_sha:
            reasons.append("missing git_tree_sha")
        if not self.reproducibility.lockfile_hash:
            reasons.append("missing lockfile_hash")
        if not self.leakage_passed:
            reasons.append("leakage_passed is False")
        if not self.split_artifact_hash:
            reasons.append("missing split_artifact_hash")
        if self.prediction_artifact is None and not self.is_synthetic:
            reasons.append("missing prediction_artifact")
        return len(reasons) == 0, reasons

    def save(self, output_dir: Path) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"{self.run_id}.json"
        path.write_text(json.dumps(self.model_dump(mode="json"), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path
