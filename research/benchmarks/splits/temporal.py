"""Chronological and multi-window out-of-time splits for financial transaction streams."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from research.benchmarks.splits.validation import (
    SplitResult,
    to_numeric_timestamps,
    validate_split_integrity,
)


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

    ts = to_numeric_timestamps(timestamps)
    n = len(ts)
    if n < 3:
        raise ValueError("At least 3 samples are required for a train/val/test split")

    order = np.argsort(ts, kind="mergesort")
    sorted_ts = ts[order]

    train_end_pos = max(1, int(np.floor(n * train_ratio)))
    train_cutoff_ts = sorted_ts[train_end_pos - 1]

    train_mask = sorted_ts <= train_cutoff_ts
    val_start_ts = train_cutoff_ts + embargo_delta

    val_nominal_end = max(train_end_pos + 1, int(np.floor(n * (train_ratio + val_ratio))))
    val_nominal_end = min(val_nominal_end, n - 1)
    val_cutoff_ts = max(sorted_ts[val_nominal_end - 1], val_start_ts)

    val_mask = (sorted_ts >= val_start_ts) & (sorted_ts <= val_cutoff_ts) & (~train_mask)
    if embargo_delta == 0.0:
        val_mask = (sorted_ts > train_cutoff_ts) & (sorted_ts <= val_cutoff_ts)

    test_start_ts = (
        (float(np.max(sorted_ts[val_mask])) + embargo_delta)
        if np.any(val_mask)
        else (val_cutoff_ts + embargo_delta)
    )
    if embargo_delta == 0.0:
        test_mask = sorted_ts > (float(np.max(sorted_ts[val_mask])) if np.any(val_mask) else val_cutoff_ts)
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


def multi_window_chronological_splits(
    timestamps: Sequence[Any],
    windows: list[tuple[float, float, float]] | None = None,
    embargo_delta: float = 1800.0,
) -> list[tuple[str, SplitResult]]:
    """Construct multiple expanding chronological OOT windows (train_end, val_end, test_end)."""
    ts = to_numeric_timestamps(timestamps)
    n = len(ts)
    order = np.argsort(ts, kind="mergesort")
    sorted_ts = ts[order]
    specs = windows or [
        (0.45, 0.55, 0.72),
        (0.55, 0.67, 0.85),
        (0.60, 0.75, 1.00),
    ]
    out: list[tuple[str, SplitResult]] = []
    for k, (tr_f, va_f, te_f) in enumerate(specs, start=1):
        tr_cut = sorted_ts[max(1, int(n * tr_f)) - 1]
        va_cut = sorted_ts[max(2, int(n * va_f)) - 1]
        te_cut = sorted_ts[min(n - 1, max(3, int(n * te_f)) - 1)]

        tr_idx = order[sorted_ts <= tr_cut]
        va_mask = (sorted_ts >= tr_cut + embargo_delta) & (sorted_ts <= va_cut)
        va_idx = order[va_mask]
        va_max = float(np.max(sorted_ts[va_mask])) if np.any(va_mask) else va_cut
        te_mask = (sorted_ts >= va_max + embargo_delta) & (sorted_ts <= te_cut)
        te_idx = order[te_mask]
        rep = validate_split_integrity(
            timestamps=ts,
            train_idx=tr_idx,
            val_idx=va_idx,
            test_idx=te_idx,
            embargo_delta=embargo_delta,
            raise_on_failure=True,
        )
        dropped = int(np.sum(sorted_ts <= te_cut)) - (len(tr_idx) + len(va_idx) + len(te_idx))
        out.append(
            (
                f"window_{k}_tr{int(tr_f*100)}_te{int(te_f*100)}",
                SplitResult(
                    train_idx=tr_idx,
                    val_idx=va_idx,
                    test_idx=te_idx,
                    dropped_embargo_count=max(0, dropped),
                    dropped_entity_overlap_count=0,
                    leakage_report=rep,
                ),
            )
        )
    return out
