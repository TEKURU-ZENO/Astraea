"""ASTRAEA ASBP-2 Split Engine (backward-compatible re-exports + immutable split artifacts)."""

from research.benchmarks.splits.entity import (
    EntitySplitResult,
    entity_disjoint_split,
    origination_time_credit_split,
)
from research.benchmarks.splits.graph import TemporalGraphSplit, elliptic_published_split
from research.benchmarks.splits.rolling_origin import RollingOriginFold, rolling_origin_splits
from research.benchmarks.splits.temporal import (
    chronological_split,
    multi_window_chronological_splits,
)
from research.benchmarks.splits.validation import (
    ImmutableSplitArtifact,
    LeakageError,
    LeakageReport,
    SplitResult,
    validate_point_in_time,
    validate_split_integrity,
)

__all__ = [
    "EntitySplitResult",
    "ImmutableSplitArtifact",
    "LeakageError",
    "LeakageReport",
    "RollingOriginFold",
    "SplitResult",
    "TemporalGraphSplit",
    "chronological_split",
    "elliptic_published_split",
    "entity_disjoint_split",
    "multi_window_chronological_splits",
    "origination_time_credit_split",
    "rolling_origin_splits",
    "validate_point_in_time",
    "validate_split_integrity",
]
