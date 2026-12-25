"""Adaptive Investigation Policies: LinUCB Contextual Bandit, Primal-Dual Constrained RL & Active Learning."""

from __future__ import annotations

import numpy as np


class LinUCBInvestigationBandit:
    """Disjoint Ridge-posterior Contextual Bandit (LinUCB) learning case recovery utility online.

    Context vector x_i encodes [1, risk_prob, log1p(exposure), epistemic_unc, urgency, evidence_quality].
    Selects top budget-feasible cases maximizing UCB(x_i) = theta^T x_i + alpha * sqrt(x_i^T A^{-1} x_i),
    then updates posterior (A, b) online from human-in-the-loop realized investigation payoffs.
    """

    def __init__(self, context_dim: int, alpha_ucb: float = 0.5, l2_reg: float = 1.0) -> None:
        self.d = context_dim
        self.alpha_ucb = alpha_ucb
        self.A = l2_reg * np.eye(context_dim, dtype=np.float64)
        self.b = np.zeros(context_dim, dtype=np.float64)
        self.n_updates = 0

    def score_candidates(self, contexts: np.ndarray) -> np.ndarray:
        X = np.asarray(contexts, dtype=np.float64)
        A_inv = np.linalg.inv(self.A)
        theta = A_inv @ self.b
        mean_est = X @ theta
        # Vectorized quadratic form x^T A^{-1} x
        var_est = np.einsum("ij,jk,ik->i", X, A_inv, X)
        return mean_est + self.alpha_ucb * np.sqrt(np.maximum(0.0, var_est))

    def select_under_budget(
        self,
        contexts: np.ndarray,
        costs: np.ndarray,
        budget: float,
    ) -> list[int]:
        ucb_scores = self.score_candidates(contexts)
        # Rank by positive UCB-per-dollar
        order = np.argsort(-(ucb_scores / np.maximum(1e-6, costs)))
        chosen: list[int] = []
        spent = 0.0
        for idx in order:
            if ucb_scores[idx] <= 0.0 and self.n_updates >= 20:
                continue
            c = float(costs[idx])
            if spent + c <= budget:
                chosen.append(int(idx))
                spent += c
        return chosen

    def update(self, contexts_selected: np.ndarray, realized_rewards: np.ndarray) -> None:
        X = np.asarray(contexts_selected, dtype=np.float64)
        r = np.asarray(realized_rewards, dtype=np.float64)
        if len(X) == 0:
            return
        self.A += X.T @ X
        self.b += X.T @ r
        self.n_updates += len(r)


class PrimalDualConstrainedRLPolicy:
    """Lagrangian Primal-Dual Constrained Policy maintaining long-run investigation budget & FP targets.

    Maintains dual shadow price lambda_cost >= 0 and lambda_fp >= 0:
      Select case i iff  expected_reward_i - lambda_cost * cost_i - lambda_fp * (1 - p_i) >= 0
      Update duals online: lambda_{t+1} = max(0, lambda_t + eta * (observed_spend - target_budget))
    """

    def __init__(
        self,
        budget_per_round: float,
        max_fp_rate: float = 0.35,
        step_size_cost: float = 0.005,
        step_size_fp: float = 5.0,
    ) -> None:
        self.budget_per_round = budget_per_round
        self.max_fp_rate = max_fp_rate
        self.step_size_cost = step_size_cost
        self.step_size_fp = step_size_fp
        self.lambda_cost: float = 1.0
        self.lambda_fp: float = 10.0

    def select_and_step(
        self,
        expected_rewards: np.ndarray,
        risk_probs: np.ndarray,
        costs: np.ndarray,
        realized_is_fraud: np.ndarray | None = None,
    ) -> list[int]:
        rew = np.asarray(expected_rewards, dtype=np.float64)
        p = np.asarray(risk_probs, dtype=np.float64)
        c = np.asarray(costs, dtype=np.float64)

        lagrangian_val = rew - self.lambda_cost * c - self.lambda_fp * (1.0 - p)
        order = np.argsort(-lagrangian_val)
        chosen: list[int] = []
        spent = 0.0
        for idx in order:
            if lagrangian_val[idx] < 0.0:
                break
            if spent + float(c[idx]) <= self.budget_per_round * 1.10:
                chosen.append(int(idx))
                spent += float(c[idx])

        # Dual ascent update keeping long-run budget & FP rate satisfied
        self.lambda_cost = float(
            max(0.0, self.lambda_cost + self.step_size_cost * (spent - self.budget_per_round))
        )
        if chosen:
            if realized_is_fraud is not None:
                obs_fp_rate = float(np.mean(1.0 - np.asarray(realized_is_fraud)[chosen]))
            else:
                obs_fp_rate = float(np.mean(1.0 - p[chosen]))
            self.lambda_fp = float(
                max(0.0, self.lambda_fp + self.step_size_fp * (obs_fp_rate - self.max_fp_rate))
            )
        return chosen


class ActiveLearningQuerySelector:
    """Selects highest value-of-information (VoI) cases for human labeling to improve future models.

    Combines epistemic uncertainty (BALD / std) with financial exposure weight log1p(EAD/amount).
    """

    def select_queries(
        self,
        epistemic_uncertainty: np.ndarray,
        exposures: np.ndarray,
        n_queries: int,
    ) -> list[int]:
        epi = np.maximum(0.0, np.asarray(epistemic_uncertainty, dtype=np.float64))
        exp_w = np.log1p(np.maximum(0.0, np.asarray(exposures, dtype=np.float64)))
        voi = epi * (1.0 + 0.25 * exp_w)
        k = min(max(0, n_queries), len(voi))
        return np.argsort(-voi)[:k].astype(int).tolist()
