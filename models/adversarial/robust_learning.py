"""Distributionally Robust Optimization (CVaR-DRO), Continual Learning, and Poisoning Defense."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from models.adversarial.drift_and_ood import MahalanobisOODDetector


class CVaRDROClassifier:
    """PyTorch CVaR Distributionally Robust Classifier minimizing worst-alpha tail risk:
        min_theta, eta  eta + (1 / alpha_cvar) * E[ max(0, loss(f_theta(x), y) - eta) ]
    With alpha_cvar = 1.0 this reduces to standard ERM; smaller alpha_cvar (e.g. 0.35) upweights
    hardest/minority/shifted subpopulations to improve worst-case & post-shift robustness.
    """

    def __init__(
        self,
        alpha_cvar: float = 0.35,
        hidden_dim: int = 48,
        epochs: int = 28,
        lr: float = 4e-3,
        seed: int = 42,
    ) -> None:
        self.name = f"cvar_dro_a{alpha_cvar:.2f}" if alpha_cvar < 0.99 else "erm_mlp_baseline"
        self.alpha_cvar = alpha_cvar
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self._scaler = StandardScaler()
        self._net: object | None = None
        self._device: object | None = None
        self._anchor_params: list[object] = []

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        group_ids: np.ndarray | None = None,
    ) -> CVaRDROClassifier:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        torch.manual_seed(self.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        Xs = np.clip(self._scaler.fit_transform(X), -8.0, 8.0).astype(np.float32)
        yt = np.asarray(y, dtype=np.float32)

        net = nn.Sequential(
            nn.Linear(Xs.shape[1], self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, 1),
        ).to(device)

        n_pos = max(1.0, float(np.sum(yt == 1.0)))
        n_neg = max(1.0, float(np.sum(yt == 0.0)))
        pos_w = torch.tensor([min(10.0, float(np.sqrt(n_neg / n_pos)))], dtype=torch.float32, device=device)
        eta = nn.Parameter(torch.tensor(0.2, dtype=torch.float32, device=device))
        opt = torch.optim.AdamW(list(net.parameters()) + [eta], lr=self.lr, weight_decay=1e-3)

        tx = torch.from_numpy(Xs).to(device)
        ty = torch.from_numpy(yt).to(device)
        g_t = torch.from_numpy(np.asarray(group_ids, dtype=np.int64)).to(device) if group_ids is not None else None

        n = len(Xs)
        batch_size = min(512, max(32, n))
        net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n, device=device)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                logits = net(tx[idx]).squeeze(-1)
                per_sample = F.binary_cross_entropy_with_logits(
                    logits, ty[idx], pos_weight=pos_w, reduction="none"
                )
                if self.alpha_cvar < 0.99:
                    cvar_loss = eta + torch.mean(F.relu(per_sample - eta)) / self.alpha_cvar
                else:
                    cvar_loss = torch.mean(per_sample)

                # Optional Group-DRO worst-group penalty across slices/time blocks
                if g_t is not None:
                    bg = g_t[idx]
                    uniq = torch.unique(bg)
                    if len(uniq) > 1:
                        g_losses = torch.stack([torch.mean(per_sample[bg == u]) for u in uniq])
                        cvar_loss = 0.5 * cvar_loss + 0.5 * torch.max(g_losses)

                opt.zero_grad()
                cvar_loss.backward()
                opt.step()

        self._net = net
        self._device = device
        # Save parameter snapshot for EWC/L2-anchored continual adaptation
        self._anchor_params = [p.detach().clone() for p in net.parameters()]
        return self

    def online_continual_update(
        self,
        X_new: np.ndarray,
        y_new: np.ndarray,
        steps: int = 12,
        lr: float = 2e-3,
        anchor_lambda: float = 0.05,
    ) -> CVaRDROClassifier:
        """Continually adapt to shifted data with L2/EWC anchor preventing catastrophic forgetting."""
        import torch
        import torch.nn.functional as F

        if self._net is None:
            raise RuntimeError("Fit CVaRDROClassifier before online_continual_update.")
        Xs = np.clip(self._scaler.transform(X_new), -8.0, 8.0).astype(np.float32)
        yt = np.asarray(y_new, dtype=np.float32)
        tx = torch.from_numpy(Xs).to(self._device)
        ty = torch.from_numpy(yt).to(self._device)

        n_pos = max(1.0, float(np.sum(yt == 1.0)))
        n_neg = max(1.0, float(np.sum(yt == 0.0)))
        pos_w = torch.tensor([min(10.0, float(np.sqrt(n_neg / n_pos)))], dtype=torch.float32, device=self._device)

        opt = torch.optim.AdamW(self._net.parameters(), lr=lr, weight_decay=1e-4)  # type: ignore[attr-defined]
        self._net.train()  # type: ignore[attr-defined]
        for _ in range(steps):
            logits = self._net(tx).squeeze(-1)  # type: ignore[operator]
            task_loss = F.binary_cross_entropy_with_logits(logits, ty, pos_weight=pos_w)
            anchor_pen = sum(
                torch.sum((p - p0).pow(2))
                for p, p0 in zip(self._net.parameters(), self._anchor_params)  # type: ignore[attr-defined]
            )
            loss = task_loss + anchor_lambda * anchor_pen
            opt.zero_grad()
            loss.backward()
            opt.step()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import torch

        if self._net is None:
            raise RuntimeError("CVaRDROClassifier must be fitted first.")
        Xs = np.clip(self._scaler.transform(X), -8.0, 8.0).astype(np.float32)
        tx = torch.from_numpy(Xs).to(self._device)
        self._net.eval()  # type: ignore[attr-defined]
        with torch.no_grad():
            probs = torch.sigmoid(self._net(tx).squeeze(-1)).detach().cpu().numpy().astype(np.float64)  # type: ignore[operator]
        return np.clip(probs, 1e-6, 1.0 - 1e-6)

    def input_gradients(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute gradient of BCE loss w.r.t. standardized inputs for evasion resilience testing."""
        import torch
        import torch.nn.functional as F

        if self._net is None:
            raise RuntimeError("CVaRDROClassifier must be fitted first.")
        Xs = np.clip(self._scaler.transform(X), -8.0, 8.0).astype(np.float32)
        tx = torch.from_numpy(Xs).to(self._device).requires_grad_(True)
        ty = torch.from_numpy(np.asarray(y, dtype=np.float32)).to(self._device)
        self._net.eval()  # type: ignore[attr-defined]
        logits = self._net(tx).squeeze(-1)  # type: ignore[operator]
        loss = F.binary_cross_entropy_with_logits(logits, ty)
        loss.backward()
        assert tx.grad is not None
        # Convert gradient from standardized space back to raw feature scale
        raw_grad = tx.grad.detach().cpu().numpy() / (self._scaler.scale_[None, :] + 1e-8)
        return raw_grad.astype(np.float64)


class PoisoningReport(BaseModel):
    n_samples: int
    flagged_count: int
    flagged_indices: list[int]
    suspicion_threshold: float


class DataPoisoningDetector:
    """Detects label-flip & high-leverage data poisoning candidates via out-of-fold loss + Mahalanobis."""

    def __init__(self, contamination: float = 0.03, seed: int = 42) -> None:
        self.contamination = contamination
        self.seed = seed

    def scan(self, X: np.ndarray, y: np.ndarray) -> tuple[PoisoningReport, np.ndarray]:
        yt = np.asarray(y, dtype=np.int64)
        n = len(yt)
        oof_prob = np.full(n, float(np.mean(yt)), dtype=np.float64)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.seed)
        scaler = StandardScaler()
        Xs = np.clip(scaler.fit_transform(X), -8.0, 8.0)

        for tr, va in skf.split(Xs, yt):
            clf = LogisticRegression(C=1.0, max_iter=300, random_state=self.seed)
            clf.fit(Xs[tr], yt[tr])
            oof_prob[va] = clf.predict_proba(Xs[va])[:, 1]

        p = np.clip(oof_prob, 1e-6, 1.0 - 1e-6)
        oof_loss = -(yt * np.log(p) + (1 - yt) * np.log(1.0 - p))
        maha = MahalanobisOODDetector().fit(X).score(X)
        maha_z = (maha - np.mean(maha)) / (np.std(maha) + 1e-8)
        loss_z = (oof_loss - np.mean(oof_loss)) / (np.std(oof_loss) + 1e-8)

        # Label flips exhibit extreme OOF cross-entropy loss; feature-poisoned outliers exhibit both
        suspicion = 0.80 * loss_z + 0.20 * np.maximum(0.0, maha_z)
        thresh = float(np.quantile(suspicion, 1.0 - self.contamination))
        flagged = np.where(suspicion >= thresh)[0].tolist()
        return (
            PoisoningReport(
                n_samples=n,
                flagged_count=len(flagged),
                flagged_indices=flagged,
                suspicion_threshold=round(thresh, 4),
            ),
            suspicion,
        )
