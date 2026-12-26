"""ASTRAEA ASBP-2 Statistical Inference Library (backward-compatible re-exports + v2 modules)."""

from research.benchmarks.statistics.block_bootstrap import (
    block_bootstrap_significance,
    moving_block_bootstrap_ci,
)
from research.benchmarks.statistics.cluster_bootstrap import (
    cluster_bootstrap_ci,
    cluster_bootstrap_significance,
    graph_connected_component_clusters,
)
from research.benchmarks.statistics.multiple_testing import (
    DieboldMarianoResult,
    benjamini_hochberg_correction,
    diebold_mariano_test,
    holm_bonferroni_correction,
    paired_permutation_test,
    synthesize_holm_bonferroni_from_artifacts,
)
from research.benchmarks.statistics.paired_bootstrap import (
    CalibrationReport,
    ConfidenceInterval,
    SignificanceTestResult,
    bootstrap_confidence_interval,
    calibration_diagnostics,
    paired_bootstrap_significance,
)
from research.benchmarks.statistics.power_analysis import (
    PowerAnalysisResult,
    estimate_power_from_bootstrap,
    simulate_rare_event_power,
)

__all__ = [
    "CalibrationReport",
    "ConfidenceInterval",
    "DieboldMarianoResult",
    "PowerAnalysisResult",
    "SignificanceTestResult",
    "benjamini_hochberg_correction",
    "block_bootstrap_significance",
    "bootstrap_confidence_interval",
    "calibration_diagnostics",
    "cluster_bootstrap_ci",
    "cluster_bootstrap_significance",
    "diebold_mariano_test",
    "estimate_power_from_bootstrap",
    "graph_connected_component_clusters",
    "holm_bonferroni_correction",
    "moving_block_bootstrap_ci",
    "paired_bootstrap_significance",
    "paired_permutation_test",
    "simulate_rare_event_power",
    "synthesize_holm_bonferroni_from_artifacts",
]
