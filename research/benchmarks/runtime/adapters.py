"""Standardized ASBP-2 Model Adapter Protocol and Baseline Wrappers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


class BenchmarkModelAdapter(Protocol):
    """Uniform interface implemented by all ASTRAEA models and published baselines."""

    model_id: str
    model_family: str

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray | None = None, y_val: np.ndarray | None = None) -> BenchmarkModelAdapter: ...
    def predict_proba(self, X: np.ndarray) -> np.ndarray: ...


@dataclass
class SklearnBinaryAdapter:
    """Adapter wrapping sklearn / classical / ensemble classifiers with optional isotonic calibration."""

    model_id: str
    model_family: str
    estimator: Any
    scale: bool = True
    calibrate: bool = False

    def __post_init__(self) -> None:
        self._scaler: StandardScaler | None = StandardScaler() if self.scale else None
        self._iso: IsotonicRegression | None = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> SklearnBinaryAdapter:
        Xtr = np.asarray(X_train, dtype=np.float64)
        ytr = np.asarray(y_train, dtype=np.int64)
        if self._scaler is not None:
            Xtr = self._scaler.fit_transform(Xtr)
        self.estimator.fit(Xtr, ytr)
        if self.calibrate and X_val is not None and y_val is not None and len(np.unique(y_val)) == 2:
            raw_val = self._raw_proba(X_val)
            self._iso = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip")
            self._iso.fit(raw_val, np.asarray(y_val, dtype=np.float64))
        return self

    def _raw_proba(self, X: np.ndarray) -> np.ndarray:
        Xv = np.asarray(X, dtype=np.float64)
        if self._scaler is not None:
            Xv = self._scaler.transform(Xv)
        if hasattr(self.estimator, "predict_proba"):
            return np.clip(self.estimator.predict_proba(Xv)[:, 1], 1e-6, 1.0 - 1e-6)
        dec = self.estimator.decision_function(Xv)
        return np.clip(1.0 / (1.0 + np.exp(-np.clip(dec, -25.0, 25.0))), 1e-6, 1.0 - 1e-6)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw = self._raw_proba(X)
        if self._iso is not None:
            return np.clip(self._iso.predict(raw), 1e-6, 1.0 - 1e-6)
        return raw


def build_tabular_baseline_adapters(seed: int = 42, fast: bool = False) -> dict[str, SklearnBinaryAdapter]:
    """Return standard classical + ensemble tabular baseline adapters for Fraud/Credit/Graph benchmarks."""
    n_trees = 120 if fast else 200
    return {
        "logistic_l2": SklearnBinaryAdapter(
            model_id="logistic_l2",
            model_family="classical",
            estimator=LogisticRegression(C=1.0, max_iter=500, class_weight="balanced", random_state=seed),
            scale=True,
            calibrate=True,
        ),
        "random_forest": SklearnBinaryAdapter(
            model_id="random_forest",
            model_family="classical",
            estimator=RandomForestClassifier(
                n_estimators=n_trees, max_depth=14, min_samples_leaf=4, class_weight="balanced_subsample", n_jobs=-1, random_state=seed
            ),
            scale=False,
            calibrate=True,
        ),
        "hist_gbdt": SklearnBinaryAdapter(
            model_id="hist_gbdt",
            model_family="gradient_boosting",
            estimator=HistGradientBoostingClassifier(
                max_iter=n_trees, max_depth=6, learning_rate=0.05, random_state=seed
            ),
            scale=False,
            calibrate=True,
        ),
        "extra_trees": SklearnBinaryAdapter(
            model_id="extra_trees",
            model_family="tabular_ensemble",
            estimator=ExtraTreesClassifier(
                n_estimators=n_trees, max_depth=16, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=-1, random_state=seed
            ),
            scale=False,
            calibrate=True,
        ),
    }
