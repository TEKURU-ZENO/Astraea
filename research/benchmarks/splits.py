"""Programmatic scientific controls: chronological splits, embargo gaps, and leakage detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


class LeakageError(ValueError):
    """Raised when a split or feature pipeline violates temporal or entity anti-leakage rules."""


@dataclass(frozen=True)
class LeakageReport:
    """Structured attestation of temporal and entity-level anti-leakage checks."""

    passed: bool
    chronological_ok: bool
    embargo_ok: bool
    index_disjoint_ok: bool
    entity_disjoint_ok: bool
    embargo_delta: float
    train_max_ts: float
    val_min_ts: float
    val_max_ts: float
    test_min_ts: float
    violations: tuple[str, ...]


@dataclass(frozen=True)
class SplitResult:
    """Chronological train/validation/test index split paired with its verified LeakageReport."""

    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    dropped_embargo_count: int
    dropped_entity_overlap_count: int
    leakage_report: LeakageReport


def _to_numeric_timestamps(timestamps: Sequence[Any]) -> np.ndarray:
    arr = np.asarray(timestamps)
    if arr.ndim != 1:
        raise ValueError("timestamps must be a 1D sequence")
    if np.issubdtype(arr.dtype, np.datetime64):
        return arr.astype("datetime64[ns]").astype(np.float64) / 1e9
    if arr.dtype == object and len(arr) > 0 and hasattr(arr[0], "timestamp"):
        return np.array([float(t.timestamp()) for t in arr], dtype=np.float64)
    return arr.astype(np.float64)


def validate_split_integrity(
    timestamps: Sequence[Any],
    train_idx: Sequence[int] | np.ndarray,
    val_idx: Sequence[int] | np.ndarray,
    test_idx: Sequence[int] | np.ndarray,
    embargo_delta: float = 0.0,
    entity_ids: Sequence[Any] | None = None,
    require_entity_disjoint: bool = False,
    raise_on_failure: bool = True,
) -> LeakageReport:
    """Audit a train/val/test split for overlap, temporal ordering, embargo, and entity leakage."""
    ts = _to_numeric_timestamps(timestamps)
    tr = np.asarray(train_idx, dtype=np.int64)
    va = np.asarray(val_idx, dtype=np.int64)
    te = np.asarray(test_idx, dtype=np.int64)

    violations: list[str] = []
    if len(tr) == 0 or len(va) == 0 or len(te) == 0:
        violations.append("One or more splits (train, val, test) are empty.")

    tr_set, va_set, te_set = set(tr.tolist()), set(va.tolist()), set(te.tolist())
    index_disjoint_ok = (
        tr_set.isdisjoint(va_set) and tr_set.isdisjoint(te_set) and va_set.isdisjoint(te_set)
    )
    if not index_disjoint_ok:
        violations.append("Index overlap detected between train, val, and/or test splits.")

    train_max = float(np.max(ts[tr])) if len(tr) else float("nan")
    val_min = float(np.min(ts[va])) if len(va) else float("nan")
    val_max = float(np.max(ts[va])) if len(va) else float("nan")
    test_min = float(np.min(ts[te])) if len(te) else float("nan")

    chronological_ok = bool(len(tr) and len(va) and len(te) and train_max <= val_min and val_max <= test_min)
    if not chronological_ok:
        violations.append(
            f"Chronological order violated: train_max={train_max}, val=[{val_min}, {val_max}], test_min={test_min}."
        )

    embargo_ok = bool(
        len(tr)
        and len(va)
        and len(te)
        and (val_min - train_max) >= embargo_delta - 1e-12
        and (test_min - val_max) >= embargo_delta - 1e-12
    )
    if not embargo_ok:
        violations.append(
            f"Embargo delta ({embargo_delta}) violated: "
            f"train->val gap={val_min - train_max:.6g}, val->test gap={test_min - val_max:.6g}."
        )

    entity_disjoint_ok = True
    if require_entity_disjoint:
        if entity_ids is None:
            entity_disjoint_ok = False
            violations.append("require_entity_disjoint=True requires entity_ids to be supplied.")
        else:
            ent = np.asarray(entity_ids)
            tr_e = set(ent[tr].tolist())
            va_e = set(ent[va].tolist())
            te_e = set(ent[te].tolist())
            ov_tv = tr_e & va_e
            ov_tt = tr_e & te_e
            ov_vt = va_e & te_e
            if ov_tv or ov_tt or ov_vt:
                entity_disjoint_ok = False
                violations.append(
                    f"Entity leakage detected across splits: "
                    f"|train∩val|={len(ov_tv)}, |train∩test|={len(ov_tt)}, |val∩test|={len(ov_vt)}."
                )

    passed = not violations
    report = LeakageReport(
        passed=passed,
        chronological_ok=chronological_ok,
        embargo_ok=embargo_ok,
        index_disjoint_ok=index_disjoint_ok,
        entity_disjoint_ok=entity_disjoint_ok,
        embargo_delta=float(embargo_delta),
        train_max_ts=train_max,
        val_min_ts=val_min,
        val_max_ts=val_max,
        test_min_ts=test_min,
        violations=tuple(violations),
    )

    if raise_on_failure and not passed:
        raise LeakageError("Split failed anti-leakage verification: " + " | ".join(violations))
    return report


def chronological_split(
    timestamps: Sequence[Any],
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    embargo_delta: float = 0.0,
    entity_ids: Sequence[Any] | None = None,
    enforce_entity_disjoint: bool = False,
) -> SplitResult:
    """Create a verified chronological train/val/test split with optional embargo & entity disjointness."""
    if not (0.0 < train_ratio < 1.0 and 0.0 < val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
        raise ValueError("train_ratio and val_ratio must be in (0, 1) and sum to < 1.0")
    if embargo_delta < 0.0:
        raise ValueError("embargo_delta must be non-negative")

    ts = _to_numeric_timestamps(timestamps)
    n = len(ts)
    if n < 3:
        raise ValueError("At least 3 samples are required for a train/val/test split")

    order = np.argsort(ts, kind="mergesort")
    sorted_ts = ts[order]

    train_end_pos = max(1, int(np.floor(n * train_ratio)))
    train_cutoff_ts = sorted_ts[train_end_pos - 1]

    # Include all tied timestamps at the exact train cutoff in train so train_max <= val_min is clean
    train_mask = sorted_ts <= train_cutoff_ts
    val_start_ts = train_cutoff_ts + embargo_delta

    # Determine validation target end timestamp based on nominal quantile position
    val_nominal_end = max(train_end_pos + 1, int(np.floor(n * (train_ratio + val_ratio))))
    val_nominal_end = min(val_nominal_end, n - 1)
    val_cutoff_ts = max(sorted_ts[val_nominal_end - 1], val_start_ts)

    val_mask = (sorted_ts >= val_start_ts) & (sorted_ts <= val_cutoff_ts) & (~train_mask)
    if embargo_delta == 0.0:
        # Avoid empty val when many timestamps tie at train_cutoff_ts
        val_mask = (sorted_ts > train_cutoff_ts) & (sorted_ts <= val_cutoff_ts)

    test_start_ts = (
        (float(np.max(sorted_ts[val_mask])) + embargo_delta)
        if np.any(val_mask)
        else (val_cutoff_ts + embargo_delta)
    )
    if embargo_delta == 0.0:
        test_mask = (sorted_ts > (float(np.max(sorted_ts[val_mask])) if np.any(val_mask) else val_cutoff_ts))
    else:
        test_mask = sorted_ts >= test_start_ts

    train_idx = order[train_mask]
    val_idx = order[val_mask]
    test_idx = order[test_mask]

    dropped_embargo = n - (len(train_idx) + len(val_idx) + len(test_idx))
    dropped_entity = 0

    if enforce_entity_disjoint:
        if entity_ids is None:
            raise ValueError("entity_ids must be provided when enforce_entity_disjoint=True")
        ent = np.asarray(entity_ids)
        train_entities = set(ent[train_idx].tolist())
        val_keep = np.array([e not in train_entities for e in ent[val_idx]], dtype=bool)
        dropped_entity += int(np.sum(~val_keep))
        val_idx = val_idx[val_keep]

        seen_entities = train_entities | set(ent[val_idx].tolist())
        test_keep = np.array([e not in seen_entities for e in ent[test_idx]], dtype=bool)
        dropped_entity += int(np.sum(~test_keep))
        test_idx = test_idx[test_keep]

    report = validate_split_integrity(
        timestamps=ts,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        embargo_delta=embargo_delta,
        entity_ids=entity_ids,
        require_entity_disjoint=enforce_entity_disjoint,
        raise_on_failure=True,
    )
    return SplitResult(
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        dropped_embargo_count=dropped_embargo,
        dropped_entity_overlap_count=dropped_entity,
        leakage_report=report,
    )


def validate_point_in_time(
    feature_timestamps: Sequence[Any],
    event_timestamps: Sequence[Any],
    raise_on_failure: bool = True,
) -> tuple[bool, list[int]]:
    """Verify strict point-in-time causality: every feature timestamp must be <= event timestamp."""
    f_ts = _to_numeric_timestamps(feature_timestamps)
    e_ts = _to_numeric_timestamps(event_timestamps)
    if len(f_ts) != len(e_ts):
        raise ValueError("feature_timestamps and event_timestamps must have identical length")
    bad_idx = np.where(f_ts > e_ts)[0].tolist()
    if bad_idx and raise_on_failure:
        raise LeakageError(
            f"Point-in-time lookahead violation on {len(bad_idx)} rows (first 5 indices: {bad_idx[:5]})."
        )
    return len(bad_idx) == 0, bad_idx
