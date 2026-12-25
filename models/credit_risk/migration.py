"""Empirical and Macro-Stressed Markov Credit Migration Matrices."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


class CreditMigrationMatrix:
    """Markov credit state transition matrix supporting multi-horizon powers and macro stress shifts."""

    def __init__(self, states: list[str], matrix: np.ndarray) -> None:
        self.states = list(states)
        self.matrix = np.asarray(matrix, dtype=np.float64)
        if self.matrix.shape != (len(self.states), len(self.states)):
            raise ValueError("Migration matrix must be square with dimension len(states)")

    @classmethod
    def fit_from_panel(
        cls,
        state_sequences: np.ndarray,
        states: list[str],
        absorbing_last_state: bool = True,
        laplace_smoothing: float = 0.5,
    ) -> CreditMigrationMatrix:
        """Estimate 1-period transition probabilities from integer state sequences of shape (N, T)."""
        seq = np.asarray(state_sequences, dtype=np.int64)
        k = len(states)
        counts = np.full((k, k), laplace_smoothing, dtype=np.float64)
        for t in range(seq.shape[1] - 1):
            cur = seq[:, t]
            nxt = seq[:, t + 1]
            for c, n in zip(cur, nxt):
                if 0 <= c < k and 0 <= n < k:
                    counts[c, n] += 1.0

        row_sums = counts.sum(axis=1, keepdims=True)
        mat = counts / np.maximum(1e-12, row_sums)
        if absorbing_last_state:
            mat[-1, :] = 0.0
            mat[-1, -1] = 1.0
        return cls(states=states, matrix=mat)

    def multi_horizon(self, steps: int) -> np.ndarray:
        """Return k-step transition matrix P^k."""
        if steps < 1:
            raise ValueError("steps must be >= 1")
        return np.linalg.matrix_power(self.matrix, steps)

    def stress_shift(self, macro_z: float, asset_correlation: float = 0.15) -> CreditMigrationMatrix:
        """Apply Merton/CreditMetrics latent-factor macro shift to each non-absorbing rating row.

        macro_z < 0 shifts probability mass toward worse ratings / default (recession stress);
        macro_z > 0 shifts mass toward upgrades (economic expansion).
        """
        k = len(self.states)
        stressed = np.zeros_like(self.matrix)
        sqrt_r = np.sqrt(asset_correlation)
        denom = np.sqrt(1.0 - asset_correlation)

        for i in range(k):
            if self.matrix[i, -1] >= 1.0 - 1e-9:
                stressed[i, -1] = 1.0
                continue
            # Cumulative right-to-left (from worst state k-1 down to best state 0)
            rev_p = self.matrix[i, ::-1]
            cdf_rev = np.cumsum(rev_p)
            shifted_cdf = np.zeros(k, dtype=np.float64)
            for j in range(k - 1):
                q = norm.ppf(np.clip(cdf_rev[j], 1e-7, 1.0 - 1e-7))
                shifted_cdf[j] = norm.cdf((q - sqrt_r * macro_z) / denom)
            shifted_cdf[k - 1] = 1.0
            shifted_rev = np.diff(np.concatenate([[0.0], shifted_cdf]))
            row = np.clip(shifted_rev[::-1], 0.0, 1.0)
            stressed[i] = row / np.maximum(1e-12, row.sum())

        return CreditMigrationMatrix(states=self.states, matrix=stressed)
