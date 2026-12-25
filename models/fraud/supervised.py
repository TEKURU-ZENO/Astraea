"""Supervised imbalanced fraud classifiers: XGBoost, HistGradientBoosting, and Logistic baseline."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class FraudClassifier(Protocol):
    name: str

    def fit(self, X: np.ndarray, y: np.ndarray) -> FraudClassifier: ...

    def predict_proba(self, X: np.ndarray) -> np.ndarray: ...


class LogisticFraudBaseline:
    """Strong L2-regularized linear baseline with class-imbalance reweighting."""

    def __init__(self, C: float = 1.0, seed: int = 42) -> None:
        self.name = "logistic_l2_balanced"
        self._pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=C, class_weight="balanced", max_iter=500, random_state=seed
                    ),
                ),
            ]
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> LogisticFraudBaseline:
        self._pipe.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self._pipe.predict_proba(X)[:, 1], dtype=np.float64)


class HistGBDTFraudModel:
    """Fast scikit-learn HistGradientBoosting classifier with balanced sample weights."""

    def __init__(self, max_iter: int = 120, max_depth: int = 5, seed: int = 42) -> None:
        self.name = "hist_gbdt"
        self._clf = HistGradientBoostingClassifier(
            max_iter=max_iter,
            max_depth=max_depth,
            learning_rate=0.06,
            l2_regularization=1.0,
            random_state=seed,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> HistGBDTFraudModel:
        yt = np.asarray(y, dtype=np.int64)
        n_pos = max(1, int(np.sum(yt == 1)))
        n_neg = max(1, int(np.sum(yt == 0)))
        weights = np.where(yt == 1, n_neg / n_pos, 1.0)
        self._clf.fit(X, yt, sample_weight=weights)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self._clf.predict_proba(X)[:, 1], dtype=np.float64)


class XGBoostFraudModel:
    """XGBoost classifier with imbalance handling and optional post-hoc isotonic calibration."""

    def __init__(
        self,
        n_estimators: int = 140,
        max_depth: int = 4,
        learning_rate: float = 0.06,
        seed: int = 42,
    ) -> None:
        self.name = "xgboost_fraud"
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.seed = seed
        self._model: object | None = None
        self._calibrator: IsotonicRegression | None = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_cal: np.ndarray | None = None,
        y_cal: np.ndarray | None = None,
    ) -> XGBoostFraudModel:
        import xgboost as xgb

        yt = np.asarray(y, dtype=np.int64)
        n_pos = max(1, int(np.sum(yt == 1)))
        n_neg = max(1, int(np.sum(yt == 0)))
        scale_pos = float(min(50.0, n_neg / n_pos))

        model = xgb.XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos,
            eval_metric="aucpr",
            random_state=self.seed,
            n_jobs=2,
        )
        model.fit(X, yt)
        self._model = model

        if X_cal is not None and y_cal is not None and len(np.unique(y_cal)) == 2:
            raw_cal = np.asarray(model.predict_proba(X_cal)[:, 1], dtype=np.float64)
            iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
            iso.fit(raw_cal, np.asarray(y_cal, dtype=np.float64))
            self._calibrator = iso
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("XGBoostFraudModel must be fitted before predict_proba.")
        raw = np.asarray(self._model.predict_proba(X)[:, 1], dtype=np.float64)  # type: ignore[attr-defined]
        if self._calibrator is not None:
            return np.asarray(self._calibrator.transform(raw), dtype=np.float64)
        return raw
