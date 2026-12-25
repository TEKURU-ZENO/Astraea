"""Engine 10 — Explainable AI: Monte Carlo Shapley Attribution & Counterfactual Explanations."""

from __future__ import annotations

from typing import Callable

import numpy as np
from pydantic import BaseModel, Field


class ShapleyExplanation(BaseModel):
    base_value: float
    prediction: float
    attributions: dict[str, float]
    top_positive_drivers: dict[str, float] = Field(default_factory=dict)
    top_negative_drivers: dict[str, float] = Field(default_factory=dict)
    efficiency_gap: float


class CounterfactualExplanation(BaseModel):
    found: bool
    original_score: float
    counterfactual_score: float
    target_threshold: float
    l1_distance: float
    feature_changes: dict[str, dict[str, float]] = Field(default_factory=dict)


class ShapleyExplainer:
    """Model-agnostic Monte Carlo permutation Shapley value estimator satisfying efficiency axiom."""

    def __init__(
        self,
        predict_fn: Callable[[np.ndarray], np.ndarray],
        background: np.ndarray,
        feature_names: list[str],
        seed: int = 42,
    ) -> None:
        self.predict_fn = predict_fn
        self.background = np.asarray(background, dtype=np.float64)
        self.feature_names = list(feature_names)
        self.seed = seed
        self.base_value = float(np.mean(self.predict_fn(self.background)))

    def explain(self, x_row: np.ndarray, n_permutations: int = 64) -> ShapleyExplanation:
        x = np.asarray(x_row, dtype=np.float64).reshape(-1)
        d = len(x)
        rng = np.random.default_rng(self.seed)
        bg_n = len(self.background)
        phi = np.zeros(d, dtype=np.float64)

        for _ in range(n_permutations):
            bg = self.background[int(rng.integers(0, bg_n))]
            perm = rng.permutation(d)
            # Build sequence of d+1 coalition states from bg -> x along permutation
            states = np.tile(bg, (d + 1, 1))
            for step, feat_idx in enumerate(perm):
                states[step + 1] = states[step]
                states[step + 1, feat_idx] = x[feat_idx]
            preds = np.asarray(self.predict_fn(states), dtype=np.float64)
            deltas = np.diff(preds)
            for step, feat_idx in enumerate(perm):
                phi[feat_idx] += deltas[step]

        phi /= float(n_permutations)
        pred_x = float(self.predict_fn(x.reshape(1, -1))[0])
        attr_map = {self.feature_names[j]: round(float(phi[j]), 5) for j in range(d)}
        pos = dict(sorted(((k, v) for k, v in attr_map.items() if v > 0), key=lambda kv: -kv[1])[:4])
        neg = dict(sorted(((k, v) for k, v in attr_map.items() if v < 0), key=lambda kv: kv[1])[:4])
        eff_gap = abs((self.base_value + float(np.sum(phi))) - pred_x)

        return ShapleyExplanation(
            base_value=round(self.base_value, 5),
            prediction=round(pred_x, 5),
            attributions=attr_map,
            top_positive_drivers=pos,
            top_negative_drivers=neg,
            efficiency_gap=round(float(eff_gap), 5),
        )


class CounterfactualExplainer:
    """Finds sparse, feasible minimal-L1 recourse counterfactuals respecting immutable features."""

    def __init__(
        self,
        predict_fn: Callable[[np.ndarray], np.ndarray],
        feature_names: list[str],
        feature_stds: np.ndarray,
        immutable_indices: set[int] | None = None,
    ) -> None:
        self.predict_fn = predict_fn
        self.feature_names = list(feature_names)
        self.feature_stds = np.maximum(1e-4, np.asarray(feature_stds, dtype=np.float64))
        self.immutable = immutable_indices or set()

    def generate(
        self,
        x_row: np.ndarray,
        target_max_score: float = 0.25,
        max_steps: int = 35,
        step_size_std: float = 0.25,
    ) -> CounterfactualExplanation:
        x_orig = np.asarray(x_row, dtype=np.float64).reshape(-1)
        x_cur = x_orig.copy()
        orig_score = float(self.predict_fn(x_orig.reshape(1, -1))[0])
        cur_score = orig_score
        d = len(x_orig)
        mutable = [j for j in range(d) if j not in self.immutable]

        for _ in range(max_steps):
            if cur_score <= target_max_score:
                break
            if not mutable:
                break
            # Evaluate single-coordinate +/- steps on all mutable features in one batch
            cands = []
            meta: list[tuple[int, float]] = []
            for j in mutable:
                delta = step_size_std * float(self.feature_stds[j])
                for sgn in (-1.0, 1.0):
                    xc = x_cur.copy()
                    xc[j] += sgn * delta
                    cands.append(xc)
                    meta.append((j, sgn * delta))
            scores = np.asarray(self.predict_fn(np.asarray(cands)), dtype=np.float64)
            best_idx = int(np.argmin(scores))
            if scores[best_idx] >= cur_score - 1e-6:
                break
            j_best, d_best = meta[best_idx]
            x_cur[j_best] += d_best
            cur_score = float(scores[best_idx])

        changes: dict[str, dict[str, float]] = {}
        for j in range(d):
            if abs(x_cur[j] - x_orig[j]) > 1e-6:
                changes[self.feature_names[j]] = {
                    "original": round(float(x_orig[j]), 4),
                    "counterfactual": round(float(x_cur[j]), 4),
                    "delta": round(float(x_cur[j] - x_orig[j]), 4),
                }
        l1 = float(np.sum(np.abs((x_cur - x_orig) / self.feature_stds)))
        return CounterfactualExplanation(
            found=bool(cur_score <= target_max_score),
            original_score=round(orig_score, 5),
            counterfactual_score=round(cur_score, 5),
            target_threshold=target_max_score,
            l1_distance=round(l1, 4),
            feature_changes=changes,
        )
