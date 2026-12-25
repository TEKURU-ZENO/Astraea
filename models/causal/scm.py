"""Structural Causal Models (SCM), Pearl do()-interventions, and Counterfactual Inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import networkx as nx
import numpy as np


@dataclass
class StructuralEquation:
    """Additive-noise structural equation V_j = f_j(parents) + U_j."""

    node: str
    parents: tuple[str, ...]
    mechanism: Callable[[dict[str, np.ndarray]], np.ndarray]
    noise_std: float = 0.1


class StructuralCausalModel:
    """Exact Structural Causal Model M = (U, V, F, P(U)) supporting do() and counterfactuals."""

    def __init__(self, equations: list[StructuralEquation]) -> None:
        self.dag = nx.DiGraph()
        self.equations: dict[str, StructuralEquation] = {}
        for eq in equations:
            self.equations[eq.node] = eq
            self.dag.add_node(eq.node)
            for p in eq.parents:
                self.dag.add_edge(p, eq.node)

        if not nx.is_directed_acyclic_graph(self.dag):
            raise ValueError("StructuralCausalModel graph must be a valid DAG (cycle detected).")
        self.topo_order: list[str] = list(nx.topological_sort(self.dag))

    def sample(
        self,
        n: int,
        interventions: dict[str, float | np.ndarray] | None = None,
        seed: int = 42,
    ) -> dict[str, np.ndarray]:
        """Draw observational (interventions=None) or interventional do(A=a) samples."""
        rng = np.random.default_rng(seed)
        do_map = interventions or {}
        values: dict[str, np.ndarray] = {}

        for node in self.topo_order:
            if node in do_map:
                val = do_map[node]
                values[node] = (
                    np.full(n, float(val), dtype=np.float64)
                    if np.isscalar(val)
                    else np.asarray(val, dtype=np.float64)
                )
            else:
                eq = self.equations[node]
                det = np.asarray(eq.mechanism(values), dtype=np.float64)
                if det.ndim == 0:
                    det = np.full(n, float(det), dtype=np.float64)
                noise = rng.normal(0.0, eq.noise_std, size=n) if eq.noise_std > 0 else 0.0
                values[node] = det + noise
        return values

    def ate(
        self,
        treatment: str,
        outcome: str,
        a1: float,
        a0: float,
        n_mc: int = 20_000,
        seed: int = 42,
    ) -> float:
        """Exact Monte Carlo interventional Average Treatment Effect E[Y|do(A=a1)] - E[Y|do(A=a0)]."""
        s1 = self.sample(n_mc, interventions={treatment: a1}, seed=seed)
        s0 = self.sample(n_mc, interventions={treatment: a0}, seed=seed)
        return float(np.mean(s1[outcome] - s0[outcome]))

    def counterfactual(
        self,
        factual: dict[str, np.ndarray],
        interventions: dict[str, float | np.ndarray],
    ) -> dict[str, np.ndarray]:
        """Pearl's 3-step counterfactual inference:
        1. Abduction: infer exogenous disturbances U_j = V_j - f_j(PA_j) from factual data.
        2. Action: replace intervened nodes with do(A = a').
        3. Prediction: propagate through mutilated SCM using abducted U_j.
        """
        n = len(next(iter(factual.values())))
        # Step 1: Abduction
        abducted_u: dict[str, np.ndarray] = {}
        for node in self.topo_order:
            eq = self.equations[node]
            det = np.asarray(eq.mechanism(factual), dtype=np.float64)
            if det.ndim == 0:
                det = np.full(n, float(det), dtype=np.float64)
            abducted_u[node] = np.asarray(factual[node], dtype=np.float64) - det

        # Steps 2 & 3: Action + Prediction
        cf: dict[str, np.ndarray] = {}
        for node in self.topo_order:
            if node in interventions:
                val = interventions[node]
                cf[node] = (
                    np.full(n, float(val), dtype=np.float64)
                    if np.isscalar(val)
                    else np.asarray(val, dtype=np.float64)
                )
            else:
                eq = self.equations[node]
                det = np.asarray(eq.mechanism(cf), dtype=np.float64)
                if det.ndim == 0:
                    det = np.full(n, float(det), dtype=np.float64)
                cf[node] = det + abducted_u[node]
        return cf


def build_credit_deterioration_scm() -> StructuralCausalModel:
    """Domain-grounded Credit Deterioration SCM separating macro shocks vs borrower decisions.

    DAG:
      macro_rate_shock -> debt_service_ratio, revenue_growth, credit_distress
      macro_unemp_shock -> revenue_growth, counterparty_stress, credit_distress
      borrower_leverage -> debt_service_ratio, credit_distress
      revenue_growth, debt_service_ratio, counterparty_stress -> credit_distress
    """
    equations = [
        StructuralEquation(
            node="macro_rate_shock",
            parents=(),
            mechanism=lambda _: np.array(0.0),
            noise_std=1.0,
        ),
        StructuralEquation(
            node="macro_unemp_shock",
            parents=("macro_rate_shock",),
            mechanism=lambda v: 0.35 * v["macro_rate_shock"],
            noise_std=0.9,
        ),
        StructuralEquation(
            node="borrower_leverage",
            parents=("macro_rate_shock",),
            mechanism=lambda v: 2.5 - 0.20 * v["macro_rate_shock"],
            noise_std=0.8,
        ),
        StructuralEquation(
            node="counterparty_stress",
            parents=("macro_unemp_shock",),
            mechanism=lambda v: 0.45 * v["macro_unemp_shock"],
            noise_std=0.6,
        ),
        StructuralEquation(
            node="revenue_growth",
            parents=("macro_rate_shock", "macro_unemp_shock", "counterparty_stress"),
            mechanism=lambda v: (
                0.04
                - 0.025 * v["macro_rate_shock"]
                - 0.040 * v["macro_unemp_shock"]
                - 0.030 * v["counterparty_stress"]
            ),
            noise_std=0.05,
        ),
        StructuralEquation(
            node="debt_service_ratio",
            parents=("borrower_leverage", "macro_rate_shock", "revenue_growth"),
            mechanism=lambda v: (
                0.20
                + 0.12 * v["borrower_leverage"]
                + 0.06 * v["macro_rate_shock"]
                - 0.50 * v["revenue_growth"]
            ),
            noise_std=0.05,
        ),
        StructuralEquation(
            node="credit_distress",
            parents=(
                "debt_service_ratio",
                "revenue_growth",
                "counterparty_stress",
                "borrower_leverage",
                "macro_unemp_shock",
            ),
            mechanism=lambda v: (
                1.80 * v["debt_service_ratio"]
                - 3.00 * v["revenue_growth"]
                + 0.35 * v["counterparty_stress"]
                + 0.25 * v["borrower_leverage"]
                + 0.20 * v["macro_unemp_shock"]
            ),
            noise_std=0.25,
        ),
    ]
    return StructuralCausalModel(equations)
