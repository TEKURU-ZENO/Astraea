"""PD Models for Engine 03: Logistic, Probit, Calibrated XGBoost, Neural Additive Model, and PIT/TTC."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


class LogisticCreditPDModel:
    """L2-regularized Logistic Regression scorecard baseline preserving natural default calibration."""

    def __init__(self, C: float = 0.5, seed: int = 42) -> None:
        self.name = "credit_logistic_l2"
        self._scaler = StandardScaler()
        self._clf = LogisticRegression(C=C, max_iter=500, random_state=seed)

    def fit(self, X: np.ndarray, y: np.ndarray) -> LogisticCreditPDModel:
        Xs = self._scaler.fit_transform(X)
        self._clf.fit(Xs, np.asarray(y, dtype=np.int64))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = self._scaler.transform(X)
        return np.asarray(self._clf.predict_proba(Xs)[:, 1], dtype=np.float64)

    @property
    def coefficients(self) -> np.ndarray:
        return np.asarray(self._clf.coef_[0], dtype=np.float64)


class ProbitCreditPDModel:
    """Econometric Probit latent-asset-threshold credit default model via statsmodels."""

    def __init__(self) -> None:
        self.name = "credit_probit"
        self._scaler = StandardScaler()
        self._res: object | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> ProbitCreditPDModel:
        import statsmodels.api as sm

        Xs = np.clip(self._scaler.fit_transform(X), -8.0, 8.0)
        exog = sm.add_constant(Xs, has_constant="add")
        model = sm.Probit(np.asarray(y, dtype=np.float64), exog)
        self._res = model.fit(disp=False, maxiter=100, method="bfgs")
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import statsmodels.api as sm

        if self._res is None:
            raise RuntimeError("ProbitCreditPDModel must be fitted before predict_proba.")
        Xs = np.clip(self._scaler.transform(X), -8.0, 8.0)
        exog = sm.add_constant(Xs, has_constant="add")
        probs = np.asarray(self._res.predict(exog), dtype=np.float64)  # type: ignore[attr-defined]
        return np.clip(probs, 1e-6, 1.0 - 1e-6)


class XGBoostCreditPDModel:
    """Calibrated XGBoost PD model with isotonic calibration on chronological validation split."""

    def __init__(
        self,
        n_estimators: int = 180,
        max_depth: int = 4,
        learning_rate: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.name = "credit_xgboost_calibrated"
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
    ) -> XGBoostCreditPDModel:
        import xgboost as xgb

        yt = np.asarray(y, dtype=np.int64)
        model = xgb.XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            eval_metric="logloss",
            random_state=self.seed,
            n_jobs=2,
        )
        model.fit(X, yt)
        self._model = model

        if X_cal is not None and y_cal is not None and len(np.unique(y_cal)) == 2:
            raw = np.asarray(model.predict_proba(X_cal)[:, 1], dtype=np.float64)
            iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
            iso.fit(raw, np.asarray(y_cal, dtype=np.float64))
            self._calibrator = iso
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("XGBoostCreditPDModel must be fitted before predict_proba.")
        raw = np.asarray(self._model.predict_proba(X)[:, 1], dtype=np.float64)  # type: ignore[attr-defined]
        if self._calibrator is not None:
            return np.asarray(self._calibrator.transform(raw), dtype=np.float64)
        return raw


class NeuralAdditiveCreditModel:
    """Interpretable PyTorch Neural Additive Model (NAM): logit(PD) = b + sum_j f_j(x_j).

    Each feature j has its own univariate shape MLP f_j(x_j), yielding exact per-feature
    additive credit risk explanations without post-hoc approximation.
    """

    def __init__(
        self,
        hidden_units: int = 16,
        epochs: int = 25,
        lr: float = 5e-3,
        seed: int = 42,
    ) -> None:
        self.name = "credit_neural_additive_model"
        self.hidden_units = hidden_units
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self._scaler = StandardScaler()
        self._net: object | None = None
        self._device: object | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> NeuralAdditiveCreditModel:
        import torch
        import torch.nn as nn

        torch.manual_seed(self.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        Xs = np.clip(self._scaler.fit_transform(X), -8.0, 8.0).astype(np.float32)
        yt = np.asarray(y, dtype=np.float32)
        n_samples, n_features = Xs.shape

        class _VectorizedNAM(nn.Module):
            """Vectorized per-feature shape networks f_j(x_j) using grouped 1x1 convolutions."""

            def __init__(self, d_feat: int, d_hid: int) -> None:
                super().__init__()
                self.d_feat = d_feat
                # Grouped conv1d with groups=d_feat gives independent MLP per feature in parallel!
                self.l1 = nn.Conv1d(d_feat, d_feat * d_hid, kernel_size=1, groups=d_feat)
                self.l2 = nn.Conv1d(d_feat * d_hid, d_feat * d_hid, kernel_size=1, groups=d_feat)
                self.out = nn.Conv1d(d_feat * d_hid, d_feat, kernel_size=1, groups=d_feat)
                self.act = nn.SiLU()
                self.drop = nn.Dropout(0.1)
                self.bias = nn.Parameter(torch.zeros(1))

            def feature_contributions(self, x: torch.Tensor) -> torch.Tensor:
                # x: (B, F) -> (B, F, 1)
                h = x.unsqueeze(-1)
                h = self.drop(self.act(self.l1(h)))
                h = self.drop(self.act(self.l2(h)))
                return self.out(h).squeeze(-1)  # (B, F)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                contribs = self.feature_contributions(x)
                return contribs.sum(dim=1) + self.bias

        net = _VectorizedNAM(n_features, self.hidden_units).to(device)
        criterion = nn.BCEWithLogitsLoss()
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-3)

        tx = torch.from_numpy(Xs).to(device)
        ty = torch.from_numpy(yt).to(device)
        batch_size = min(512, max(32, n_samples))

        net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n_samples, device=device)
            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                logits = net(tx[idx])
                loss = criterion(logits, ty[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()

        self._net = net
        self._device = device
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import torch

        if self._net is None:
            raise RuntimeError("NeuralAdditiveCreditModel must be fitted first.")
        Xs = np.clip(self._scaler.transform(X), -8.0, 8.0).astype(np.float32)
        self._net.eval()  # type: ignore[attr-defined]
        with torch.no_grad():
            tx = torch.from_numpy(Xs).to(self._device)
            logits = self._net(tx)  # type: ignore[operator]
            probs = torch.sigmoid(logits).detach().cpu().numpy().astype(np.float64)
        return np.clip(probs, 1e-6, 1.0 - 1e-6)

    def explain_contributions(self, X: np.ndarray) -> np.ndarray:
        """Return exact per-feature log-odds shape function values f_j(x_j) of shape (N, F)."""
        import torch

        if self._net is None:
            raise RuntimeError("NeuralAdditiveCreditModel must be fitted first.")
        Xs = np.clip(self._scaler.transform(X), -8.0, 8.0).astype(np.float32)
        self._net.eval()  # type: ignore[attr-defined]
        with torch.no_grad():
            tx = torch.from_numpy(Xs).to(self._device)
            contribs = self._net.feature_contributions(tx)  # type: ignore[attr-defined]
        return contribs.detach().cpu().numpy().astype(np.float64)


class PitTtcConverter:
    """Explicit Vasicek one-factor translator between Through-the-Cycle (TTC) and Point-in-Time (PIT) PD.

    Under Merton/Vasicek single-factor credit model:
        PD_PIT(z) = Phi( (Phi^{-1}(PD_TTC) - sqrt(rho) * z) / sqrt(1 - rho) )
    where z > 0 represents economic expansion and z < 0 represents macroeconomic recession stress.
    """

    def __init__(self, asset_correlation: float = 0.15) -> None:
        if not (0.0 < asset_correlation < 1.0):
            raise ValueError("asset_correlation rho must be in (0, 1)")
        self.rho = asset_correlation

    def ttc_to_pit(self, pd_ttc: np.ndarray | float, macro_z: float) -> np.ndarray:
        p = np.clip(np.asarray(pd_ttc, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        thresh = norm.ppf(p)
        pit = norm.cdf((thresh - np.sqrt(self.rho) * macro_z) / np.sqrt(1.0 - self.rho))
        return np.clip(pit, 1e-6, 1.0 - 1e-6)

    def pit_to_ttc(self, pd_pit: np.ndarray | float, macro_z: float) -> np.ndarray:
        p = np.clip(np.asarray(pd_pit, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        pit_q = norm.ppf(p)
        ttc = norm.cdf(pit_q * np.sqrt(1.0 - self.rho) + np.sqrt(self.rho) * macro_z)
        return np.clip(ttc, 1e-6, 1.0 - 1e-6)
