"""Financial Contagion Simulator: Eisenberg-Noe Clearing Cascades & DebtRank Systemic Importance."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field


class ClearingCascadeReport(BaseModel):
    institutions: list[str]
    total_obligations: float
    total_cleared_payments: float
    system_shortfall: float
    defaulted_institutions: list[str]
    cascade_rounds: int
    residual_equity: dict[str, float]
    clearing_ratios: dict[str, float]


class DebtRankReport(BaseModel):
    shocked_entity: str
    initial_shock_fraction: float
    system_debtrank: float  # fraction of total system equity eroded by contagion (excluding initial shock)
    total_equity_lost: float
    propagation_rounds: int
    final_distress_by_entity: dict[str, float] = Field(default_factory=dict)


class EisenbergNoeClearingEngine:
    """Exact Eisenberg-Noe (2001) fictitious default algorithm for interbank/counterparty networks.

    Given nominal liability matrix L (L[i, j] = amount entity i owes entity j) and external liquid
    assets e_i, finds the unique clearing payment vector p* satisfying:
        p*_i = min( p_bar_i,  e_i + sum_j Pi_{j,i} p*_j )
    where p_bar_i = sum_j L[i, j] and Pi_{i,j} = L[i, j] / p_bar_i.
    """

    def clear(
        self,
        institutions: list[str],
        liability_matrix: np.ndarray,
        external_assets: np.ndarray,
        max_iter: int = 200,
        tol: float = 1e-6,
    ) -> ClearingCascadeReport:
        L = np.maximum(0.0, np.asarray(liability_matrix, dtype=np.float64))
        np.fill_diagonal(L, 0.0)
        e = np.maximum(0.0, np.asarray(external_assets, dtype=np.float64))
        n = len(institutions)
        if L.shape != (n, n) or len(e) != n:
            raise ValueError("Dimensions of institutions, liability_matrix, and external_assets must match.")

        p_bar = L.sum(axis=1)
        Pi = np.zeros_like(L)
        nonzero = p_bar > 0.0
        Pi[nonzero] = L[nonzero] / p_bar[nonzero, None]

        # Monotone fixed-point iteration from p = p_bar downwards converges to maximal clearing vector p*
        p = p_bar.copy()
        rounds = 0
        default_sets_seen: list[set[int]] = []
        for it in range(1, max_iter + 1):
            inflows = Pi.T @ p
            p_next = np.minimum(p_bar, np.maximum(0.0, e + inflows))
            cur_def = set(np.where((p_bar > 0) & (p_next < p_bar - tol))[0].tolist())
            if not default_sets_seen or cur_def != default_sets_seen[-1]:
                default_sets_seen.append(cur_def)
            if np.max(np.abs(p_next - p)) < tol:
                p = p_next
                rounds = it
                break
            p = p_next
            rounds = it

        final_inflows = Pi.T @ p
        equity = np.maximum(0.0, e + final_inflows - p_bar)
        defaulted = [
            institutions[i] for i in range(n) if p_bar[i] > 0.0 and p[i] < p_bar[i] - 1e-4
        ]
        ratios = {
            institutions[i]: round(float(p[i] / p_bar[i]) if p_bar[i] > 0 else 1.0, 4)
            for i in range(n)
        }
        return ClearingCascadeReport(
            institutions=list(institutions),
            total_obligations=round(float(np.sum(p_bar)), 2),
            total_cleared_payments=round(float(np.sum(p)), 2),
            system_shortfall=round(float(np.sum(p_bar - p)), 2),
            defaulted_institutions=defaulted,
            cascade_rounds=max(1, len(default_sets_seen) - 1 if len(default_sets_seen) > 1 else 1),
            residual_equity={institutions[i]: round(float(equity[i]), 2) for i in range(n)},
            clearing_ratios=ratios,
        )


class DebtRankContagionModel:
    """Battiston et al. (2012) Linear DebtRank capital-erosion network contagion model.

    Exposure matrix A[i, j] = financial exposure of institution i to counterparty j (loss to i if j defaults).
    Vulnerability matrix W[i, j] = min(1.0, A[i, j] / Equity_i).
    """

    def propagate(
        self,
        institutions: list[str],
        exposure_matrix: np.ndarray,
        equity_buffers: np.ndarray,
        shocked_index: int,
        initial_shock: float = 1.0,
        max_rounds: int = 50,
    ) -> DebtRankReport:
        A = np.maximum(0.0, np.asarray(exposure_matrix, dtype=np.float64))
        np.fill_diagonal(A, 0.0)
        E = np.maximum(1e-6, np.asarray(equity_buffers, dtype=np.float64))
        n = len(institutions)

        W = np.minimum(1.0, A / E[:, None])
        h = np.zeros(n, dtype=np.float64)
        h_prev = np.zeros(n, dtype=np.float64)
        h[shocked_index] = float(np.clip(initial_shock, 0.0, 1.0))

        rounds = 0
        for r in range(1, max_rounds + 1):
            dh = np.maximum(0.0, h - h_prev)
            if np.max(dh) < 1e-8:
                break
            h_prev = h.copy()
            h = np.minimum(1.0, h + W @ dh)
            rounds = r

        weights = E / float(np.sum(E))
        init_h = np.zeros(n, dtype=np.float64)
        init_h[shocked_index] = float(np.clip(initial_shock, 0.0, 1.0))
        # DebtRank = additional fractional system equity eroded beyond the initial shock
        dr = float(np.sum(weights * (h - init_h)))
        total_loss = float(np.sum(E * h))
        return DebtRankReport(
            shocked_entity=institutions[shocked_index],
            initial_shock_fraction=float(initial_shock),
            system_debtrank=round(dr, 5),
            total_equity_lost=round(total_loss, 2),
            propagation_rounds=rounds,
            final_distress_by_entity={institutions[i]: round(float(h[i]), 4) for i in range(n)},
        )

    def rank_systemic_importance(
        self,
        institutions: list[str],
        exposure_matrix: np.ndarray,
        equity_buffers: np.ndarray,
        initial_shock: float = 1.0,
    ) -> list[DebtRankReport]:
        """Rank all institutions from most to least systemically important via DebtRank."""
        reports = [
            self.propagate(institutions, exposure_matrix, equity_buffers, i, initial_shock=initial_shock)
            for i in range(len(institutions))
        ]
        reports.sort(key=lambda r: (-r.system_debtrank, -r.total_equity_lost))
        return reports
