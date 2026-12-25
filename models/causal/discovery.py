"""Causal Discovery (PC-style partial-correlation skeleton & v-structures) & Linear Bayesian Network."""

from __future__ import annotations

from itertools import combinations

import networkx as nx
import numpy as np
from pydantic import BaseModel, Field
from scipy.stats import norm


def _fisher_z_pvalue(data: np.ndarray, i: int, j: int, cond_set: tuple[int, ...]) -> tuple[float, float]:
    """Partial correlation and Fisher-z two-sided p-value for X_i _|_ X_j | X_{cond_set}."""
    n = data.shape[0]
    if not cond_set:
        r = float(np.corrcoef(data[:, i], data[:, j])[0, 1])
    else:
        Z = data[:, list(cond_set)]
        Z_aug = np.column_stack([np.ones(n), Z])
        ri = data[:, i] - Z_aug @ np.linalg.lstsq(Z_aug, data[:, i], rcond=None)[0]
        rj = data[:, j] - Z_aug @ np.linalg.lstsq(Z_aug, data[:, j], rcond=None)[0]
        denom = float(np.sqrt(np.sum(ri**2) * np.sum(rj**2)))
        r = float(np.sum(ri * rj) / denom) if denom > 1e-12 else 0.0

    r = float(np.clip(r, -0.999999, 0.999999))
    dof = max(1, n - len(cond_set) - 3)
    z = 0.5 * np.log((1.0 + r) / (1.0 - r)) * np.sqrt(dof)
    pval = float(2.0 * (1.0 - norm.cdf(abs(z))))
    return r, pval


class DiscoveredCausalGraph(BaseModel):
    variables: list[str]
    undirected_skeleton: list[tuple[str, str]] = Field(default_factory=list)
    directed_edges: list[tuple[str, str]] = Field(default_factory=list)
    separating_sets: dict[str, list[str]] = Field(default_factory=dict)


class PCStyleCausalDiscovery:
    """Constraint-based PC causal discovery using Fisher-z conditional independence tests."""

    def __init__(self, alpha: float = 0.01, max_cond_size: int = 2) -> None:
        self.alpha = alpha
        self.max_cond_size = max_cond_size

    def discover(self, data: np.ndarray, variable_names: list[str]) -> DiscoveredCausalGraph:
        arr = np.asarray(data, dtype=np.float64)
        p = arr.shape[1]
        if len(variable_names) != p:
            raise ValueError("variable_names length must match data columns")

        # Start with complete undirected graph
        skel = nx.complete_graph(p)
        sepsets: dict[tuple[int, int], tuple[int, ...]] = {}

        for cond_size in range(self.max_cond_size + 1):
            edges_to_test = list(skel.edges())
            for i, j in edges_to_test:
                if not skel.has_edge(i, j):
                    continue
                nbrs_i = [k for k in skel.neighbors(i) if k != j]
                if len(nbrs_i) < cond_size:
                    continue
                removed = False
                for cond in combinations(nbrs_i, cond_size):
                    _, pval = _fisher_z_pvalue(arr, i, j, cond)
                    if pval > self.alpha:
                        skel.remove_edge(i, j)
                        sepsets[(min(i, j), max(i, j))] = cond
                        removed = True
                        break
                if removed:
                    continue

        # Orient v-structures (unshielded colliders i -> k <- j when k not in sepset(i, j))
        directed: set[tuple[int, int]] = set()
        for k in range(p):
            nbrs = sorted(skel.neighbors(k))
            for i, j in combinations(nbrs, 2):
                if skel.has_edge(i, j):
                    continue  # shielded triple
                sep = sepsets.get((min(i, j), max(i, j)), ())
                if k not in sep:
                    directed.add((i, k))
                    directed.add((j, k))

        undirected_named = [(variable_names[u], variable_names[v]) for u, v in sorted(skel.edges())]
        directed_named = [(variable_names[u], variable_names[v]) for u, v in sorted(directed)]
        sep_named = {
            f"{variable_names[u]}--{variable_names[v]}": [variable_names[c] for c in cond]
            for (u, v), cond in sepsets.items()
        }

        return DiscoveredCausalGraph(
            variables=list(variable_names),
            undirected_skeleton=undirected_named,
            directed_edges=directed_named,
            separating_sets=sep_named,
        )
