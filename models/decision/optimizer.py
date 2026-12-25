"""Bayesian Decision Theory & Exact MILP Investigation Optimizer (Engine 09)."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field
from scipy.optimize import Bounds, LinearConstraint, milp


class InvestigationCandidate(BaseModel):
    """Single alert/case competing for finite human investigator capacity."""

    case_id: str
    entity_id: str
    queue: str = "fraud"  # fraud | aml_network | credit_review
    risk_probability: float = Field(..., ge=0.0, le=1.0)
    expected_loss_exposure: float = Field(..., ge=0.0)
    epistemic_uncertainty: float = Field(default=0.0, ge=0.0)
    evidence_quality: float = Field(default=1.0, ge=0.0, le=1.0)
    urgency: float = Field(default=0.5, ge=0.0, le=1.0)
    investigation_cost: float = Field(default=25.0, gt=0.0)
    customer_friction_cost: float = Field(default=15.0, ge=0.0)
    recovery_efficiency: float = Field(default=0.85, ge=0.0, le=1.0)


class OptimizationResult(BaseModel):
    policy_name: str
    selected_indices: list[int]
    selected_case_ids: list[str]
    n_selected: int
    total_investigation_cost: float
    budget_limit: float
    expected_net_utility: float
    expected_loss_prevented: float
    expected_false_positives: float
    expected_yield_per_dollar_cost: float


def compute_expected_utilities(
    candidates: list[InvestigationCandidate],
    uncertainty_penalty_lambda: float = 50.0,
    urgency_weight: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-case (expected_net_utility, expected_loss_prevented, expected_fp_indicator)."""
    n = len(candidates)
    eu = np.zeros(n, dtype=np.float64)
    el_prev = np.zeros(n, dtype=np.float64)
    exp_fp = np.zeros(n, dtype=np.float64)
    for i, c in enumerate(candidates):
        p = float(c.risk_probability)
        loss_saved = p * c.recovery_efficiency * c.expected_loss_exposure * (
            0.7 + 0.3 * c.evidence_quality
        ) * (1.0 + urgency_weight * c.urgency)
        fp_cost = (1.0 - p) * c.customer_friction_cost
        unc_pen = uncertainty_penalty_lambda * c.epistemic_uncertainty
        eu[i] = loss_saved - fp_cost - c.investigation_cost - unc_pen
        el_prev[i] = p * c.recovery_efficiency * c.expected_loss_exposure
        exp_fp[i] = 1.0 - p
    return eu, el_prev, exp_fp


class MILPInvestigationOptimizer:
    """Exact Mixed-Integer Linear Programming (HiGHS) investigation portfolio optimizer.

    Maximizes sum_i pi_i * E[U_i] subject to:
      1) sum_i cost_i * pi_i <= budget
      2) optional per-queue investigator capacity constraints sum_{i in q} pi_i <= cap_q
      3) optional expected false-positive ceiling sum_i (1 - p_i) * pi_i <= max_expected_fps
    """

    def __init__(
        self,
        uncertainty_penalty_lambda: float = 50.0,
        urgency_weight: float = 0.15,
        allow_negative_utility: bool = False,
    ) -> None:
        self.uncertainty_penalty_lambda = uncertainty_penalty_lambda
        self.urgency_weight = urgency_weight
        self.allow_negative_utility = allow_negative_utility

    def optimize(
        self,
        candidates: list[InvestigationCandidate],
        budget: float,
        queue_capacities: dict[str, int] | None = None,
        max_expected_fps: float | None = None,
    ) -> OptimizationResult:
        n = len(candidates)
        if n == 0 or budget <= 0.0:
            return OptimizationResult(
                policy_name="milp_expected_utility",
                selected_indices=[],
                selected_case_ids=[],
                n_selected=0,
                total_investigation_cost=0.0,
                budget_limit=budget,
                expected_net_utility=0.0,
                expected_loss_prevented=0.0,
                expected_false_positives=0.0,
                expected_yield_per_dollar_cost=0.0,
            )

        eu, el_prev, exp_fp = compute_expected_utilities(
            candidates,
            uncertainty_penalty_lambda=self.uncertainty_penalty_lambda,
            urgency_weight=self.urgency_weight,
        )
        costs = np.array([c.investigation_cost for c in candidates], dtype=np.float64)

        # Prune strictly negative utility cases unless explicitly allowed (speeds up large N!)
        if not self.allow_negative_utility:
            active_idx = np.where(eu > 0.0)[0]
        else:
            active_idx = np.arange(n)

        if len(active_idx) == 0:
            return OptimizationResult(
                policy_name="milp_expected_utility",
                selected_indices=[],
                selected_case_ids=[],
                n_selected=0,
                total_investigation_cost=0.0,
                budget_limit=budget,
                expected_net_utility=0.0,
                expected_loss_prevented=0.0,
                expected_false_positives=0.0,
                expected_yield_per_dollar_cost=0.0,
            )

        m = len(active_idx)
        c_obj = -eu[active_idx]  # milp minimizes c^T x
        a_rows: list[np.ndarray] = [costs[active_idx]]
        ub_list: list[float] = [float(budget)]

        if max_expected_fps is not None:
            a_rows.append(exp_fp[active_idx])
            ub_list.append(float(max_expected_fps))

        if queue_capacities:
            for q_name, cap in queue_capacities.items():
                mask = np.array(
                    [1.0 if candidates[i].queue == q_name else 0.0 for i in active_idx],
                    dtype=np.float64,
                )
                if np.any(mask > 0):
                    a_rows.append(mask)
                    ub_list.append(float(cap))

        A = np.vstack(a_rows)
        constraints = LinearConstraint(A, lb=-np.inf, ub=np.asarray(ub_list, dtype=np.float64))
        bounds = Bounds(lb=np.zeros(m), ub=np.ones(m))
        integrality = np.ones(m, dtype=np.int64)

        res = milp(c=c_obj, integrality=integrality, bounds=bounds, constraints=constraints)
        if res.success and res.x is not None:
            chosen_local = np.where(res.x > 0.5)[0]
            chosen = [int(active_idx[k]) for k in chosen_local]
        else:
            # Deterministic greedy utility-per-dollar fallback if solver hits limit
            ratio_ord = active_idx[np.argsort(-(eu[active_idx] / np.maximum(1e-6, costs[active_idx])))]
            chosen = []
            spent = 0.0
            for idx_i in ratio_ord:
                if spent + costs[idx_i] <= budget:
                    chosen.append(int(idx_i))
                    spent += float(costs[idx_i])

        chosen.sort(key=lambda i: -eu[i])
        tot_cost = float(np.sum(costs[chosen])) if chosen else 0.0
        tot_eu = float(np.sum(eu[chosen])) if chosen else 0.0
        tot_el = float(np.sum(el_prev[chosen])) if chosen else 0.0
        tot_fp = float(np.sum(exp_fp[chosen])) if chosen else 0.0

        return OptimizationResult(
            policy_name="milp_expected_utility",
            selected_indices=chosen,
            selected_case_ids=[candidates[i].case_id for i in chosen],
            n_selected=len(chosen),
            total_investigation_cost=round(tot_cost, 2),
            budget_limit=round(budget, 2),
            expected_net_utility=round(tot_eu, 2),
            expected_loss_prevented=round(tot_el, 2),
            expected_false_positives=round(tot_fp, 3),
            expected_yield_per_dollar_cost=round(tot_el / max(1.0, tot_cost), 3),
        )

    def pareto_frontier(
        self,
        candidates: list[InvestigationCandidate],
        budget: float,
        fp_caps: list[float],
    ) -> list[OptimizationResult]:
        """Trace multi-objective Pareto frontier trading off expected loss prevented vs. FP cap."""
        return [self.optimize(candidates, budget=budget, max_expected_fps=cap) for cap in fp_caps]


def greedy_score_baseline(
    candidates: list[InvestigationCandidate],
    budget: float,
) -> OptimizationResult:
    """Conventional baseline ranking strictly by risk_probability without dollar/utility optimization."""
    order = sorted(range(len(candidates)), key=lambda i: -candidates[i].risk_probability)
    chosen: list[int] = []
    spent = 0.0
    for i in order:
        if spent + candidates[i].investigation_cost <= budget:
            chosen.append(i)
            spent += candidates[i].investigation_cost

    eu, el_prev, exp_fp = compute_expected_utilities(candidates)
    tot_eu = float(np.sum(eu[chosen])) if chosen else 0.0
    tot_el = float(np.sum(el_prev[chosen])) if chosen else 0.0
    tot_fp = float(np.sum(exp_fp[chosen])) if chosen else 0.0
    return OptimizationResult(
        policy_name="greedy_score_only_topk",
        selected_indices=chosen,
        selected_case_ids=[candidates[i].case_id for i in chosen],
        n_selected=len(chosen),
        total_investigation_cost=round(spent, 2),
        budget_limit=round(budget, 2),
        expected_net_utility=round(tot_eu, 2),
        expected_loss_prevented=round(tot_el, 2),
        expected_false_positives=round(tot_fp, 3),
        expected_yield_per_dollar_cost=round(tot_el / max(1.0, spent), 3),
    )
