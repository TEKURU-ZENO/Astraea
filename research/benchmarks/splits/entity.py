"""Entity-disjoint borrower holdouts and chronological origination-time credit splits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from sklearn.model_selection import GroupShuffleSplit


@dataclass(frozen=True)
class EntitySplitResult:
    """Verified entity-disjoint train/val/test split (no borrower/account leakage)."""

    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    entity_disjoint_verified: bool
    protocol_type: str


def entity_disjoint_split(
    entity_ids: Sequence[Any],
    y: np.ndarray | None = None,
    test_size: float = 0.25,
    val_size: float = 0.15,
    seed: int = 42,
) -> EntitySplitResult:
    """Guarantee strict zero-overlap across unique entities between train, calibration/val, and test."""
    groups = np.asarray(entity_ids)
    n = len(groups)
    idx = np.arange(n, dtype=np.int64)

    gss_te = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trval_idx, test_idx = next(gss_te.split(idx, y, groups=groups))

    rel_val = val_size / max(1e-6, 1.0 - test_size)
    gss_va = GroupShuffleSplit(n_splits=1, test_size=rel_val, random_state=seed + 1)
    tr_rel, va_rel = next(gss_va.split(trval_idx, y[trval_idx] if y is not None else None, groups=groups[trval_idx]))
    train_idx = trval_idx[tr_rel]
    val_idx = trval_idx[va_rel]

    tr_e, va_e, te_e = set(groups[train_idx].tolist()), set(groups[val_idx].tolist()), set(groups[test_idx].tolist())
    assert tr_e.isdisjoint(va_e) and tr_e.isdisjoint(te_e) and va_e.isdisjoint(te_e), "Entity overlap detected!"
    return EntitySplitResult(
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        entity_disjoint_verified=True,
        protocol_type="borrower_disjoint_holdout",
    )


def origination_time_credit_split(
    origination_periods: np.ndarray,
    borrower_ids: Sequence[Any],
    train_max_period: int,
    val_max_period: int,
) -> EntitySplitResult:
    """Strict chronological origination-time credit split with borrower-disjointness verification."""
    per = np.asarray(origination_periods, dtype=np.int64)
    ent = np.asarray(borrower_ids)
    train_idx = np.where(per <= train_max_period)[0]
    val_idx = np.where((per > train_max_period) & (per <= val_max_period))[0]
    test_idx = np.where(per > val_max_period)[0]

    tr_e = set(ent[train_idx].tolist())
    val_keep = np.array([e not in tr_e for e in ent[val_idx]], dtype=bool)
    val_idx = val_idx[val_keep]
    seen_e = tr_e | set(ent[val_idx].tolist())
    test_keep = np.array([e not in seen_e for e in ent[test_idx]], dtype=bool)
    test_idx = test_idx[test_keep]

    assert len(train_idx) > 0 and len(val_idx) > 0 and len(test_idx) > 0
    return EntitySplitResult(
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        entity_disjoint_verified=True,
        protocol_type="chronological_origination_oot_borrower_disjoint",
    )
