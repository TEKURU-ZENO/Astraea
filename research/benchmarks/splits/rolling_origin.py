"""Rolling-origin expanding-window splits for macroeconomic and portfolio tail-risk backtesting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RollingOriginFold:
    """Single expanding-window forecast origin (strictly causal: train <= origin, test = origin + h)."""

    origin_idx: int
    train_end_idx: int
    target_idx: int
    horizon: int


def rolling_origin_splits(
    n_obs: int,
    initial_train_size: int,
    horizon: int = 1,
    step: int = 1,
) -> list[RollingOriginFold]:
    """Generate expanding-window rolling-origin folds with strict causal horizon gap."""
    if initial_train_size < 8 or horizon < 1 or initial_train_size + horizon > n_obs:
        raise ValueError("Invalid rolling-origin parameters for series length.")
    folds: list[RollingOriginFold] = []
    for origin in range(initial_train_size - 1, n_obs - horizon, step):
        folds.append(
            RollingOriginFold(
                origin_idx=origin,
                train_end_idx=origin + 1,
                target_idx=origin + horizon,
                horizon=horizon,
            )
        )
    return folds
