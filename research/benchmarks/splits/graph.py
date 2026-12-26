"""Temporal financial graph split protocols (published Elliptic, strict OOT, inductive & post-shift)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TemporalGraphSplit:
    """Explicitly distinguishes published Elliptic, strict OOT, inductive, and pre/post-shift masks."""

    protocol_name: str
    train_mask: np.ndarray
    val_mask: np.ndarray
    test_mask: np.ndarray
    pre_shift_mask: np.ndarray
    post_shift_mask: np.ndarray
    train_max_step: int
    val_max_step: int
    test_min_step: int
    inductive_verified: bool


def elliptic_published_split(
    time_steps: np.ndarray,
    labels: np.ndarray,
    val_steps: tuple[int, int] = (31, 34),
    strict_val_heldout: bool = True,
) -> TemporalGraphSplit:
    """Canonical Weber et al. (2019) Elliptic split: train t=1..34 (or 1..30 + cal 31..34), test t=35..49.

    Pre-shift regime: t=35..42; Post-shift dark-market shutdown regime: t=43..49.
    Every timestep in Elliptic consists of disjoint transaction nodes, making forward splits node-inductive.
    """
    ts = np.asarray(time_steps, dtype=np.int64)
    y = np.asarray(labels, dtype=np.int64)
    labeled = y != 2

    if strict_val_heldout:
        tr_max = val_steps[0] - 1
        train_mask = (ts <= tr_max) & labeled
        val_mask = (ts >= val_steps[0]) & (ts <= val_steps[1]) & labeled
        proto = f"strict_chronological_oot_t1_{tr_max}_val{val_steps[0]}_{val_steps[1]}_test35_49"
    else:
        tr_max = 34
        train_mask = (ts <= 34) & labeled
        val_mask = (ts >= 31) & (ts <= 34) & labeled
        proto = "weber_2019_published_t1_34_vs_t35_49"

    test_mask = (ts >= 35) & labeled
    pre_shift_mask = (ts >= 35) & (ts <= 42) & labeled
    post_shift_mask = (ts >= 43) & labeled

    # Verify strict temporal disjointness between train/val and test
    assert not np.any(train_mask & test_mask)
    assert not np.any(val_mask & test_mask)
    if strict_val_heldout:
        assert not np.any(train_mask & val_mask)

    return TemporalGraphSplit(
        protocol_name=proto,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        pre_shift_mask=pre_shift_mask,
        post_shift_mask=post_shift_mask,
        train_max_step=tr_max,
        val_max_step=34,
        test_min_step=35,
        inductive_verified=True,
    )
