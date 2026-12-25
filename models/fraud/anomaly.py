"""Unsupervised and Zero-Day Fraud Anomaly Detectors (IsolationForest + PyTorch VAE)."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


class IsolationFraudDetector:
    """Unsupervised Isolation Forest trained on normal behavior for zero-day anomaly scoring."""

    def __init__(self, n_estimators: int = 120, contamination: float = 0.05, seed: int = 42) -> None:
        self.name = "isolation_forest_zeroday"
        self._scaler = StandardScaler()
        self._iso = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=seed,
            n_jobs=2,
        )
        self._score_min = 0.0
        self._score_max = 1.0

    def fit(self, X_normal: np.ndarray) -> IsolationFraudDetector:
        Xs = self._scaler.fit_transform(X_normal)
        self._iso.fit(Xs)
        raw = -self._iso.score_samples(Xs)
        self._score_min = float(np.percentile(raw, 1))
        self._score_max = float(np.percentile(raw, 99.5)) + 1e-6
        return self

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """Return normalized anomaly score in [0, 1] where higher = more anomalous."""
        Xs = self._scaler.transform(X)
        raw = -self._iso.score_samples(Xs)
        norm = (raw - self._score_min) / (self._score_max - self._score_min)
        return np.clip(norm, 0.0, 1.0)


class VAEFraudDetector:
    """PyTorch Variational Autoencoder trained on normal financial behavior for zero-day discovery."""

    def __init__(
        self,
        latent_dim: int = 6,
        hidden_dim: int = 32,
        epochs: int = 20,
        lr: float = 3e-3,
        beta_kl: float = 0.2,
        seed: int = 42,
    ) -> None:
        self.name = "vae_zeroday"
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr
        self.beta_kl = beta_kl
        self.seed = seed
        self._scaler = StandardScaler()
        self._net: object | None = None
        self._score_low = 0.0
        self._score_high = 1.0

    def fit(self, X_normal: np.ndarray) -> VAEFraudDetector:
        import torch
        import torch.nn as nn

        torch.manual_seed(self.seed)
        Xs = self._scaler.fit_transform(X_normal).astype(np.float32)
        in_dim = Xs.shape[1]

        class _TabularVAE(nn.Module):
            def __init__(self, d_in: int, d_hid: int, d_lat: int) -> None:
                super().__init__()
                self.enc = nn.Sequential(
                    nn.Linear(d_in, d_hid),
                    nn.SiLU(),
                    nn.Linear(d_hid, d_hid),
                    nn.SiLU(),
                )
                self.mu = nn.Linear(d_hid, d_lat)
                self.logvar = nn.Linear(d_hid, d_lat)
                self.dec = nn.Sequential(
                    nn.Linear(d_lat, d_hid),
                    nn.SiLU(),
                    nn.Linear(d_hid, d_in),
                )

            def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                h = self.enc(x)
                mu = self.mu(h)
                logvar = torch.clamp(self.logvar(h), -8.0, 4.0)
                if self.training:
                    std = torch.exp(0.5 * logvar)
                    z = mu + torch.randn_like(std) * std
                else:
                    z = mu
                return self.dec(z), mu, logvar

        net = _TabularVAE(in_dim, self.hidden_dim, self.latent_dim)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        tensor_x = torch.from_numpy(Xs)
        batch_size = min(256, max(16, len(Xs)))

        net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(len(tensor_x))
            for start in range(0, len(tensor_x), batch_size):
                bx = tensor_x[perm[start : start + batch_size]]
                recon, mu, logvar = net(bx)
                recon_loss = torch.mean((recon - bx) ** 2, dim=1)
                kl = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1)
                loss = torch.mean(recon_loss + self.beta_kl * kl)
                opt.zero_grad()
                loss.backward()
                opt.step()

        self._net = net
        raw_norm = self._raw_elbo_score(Xs)
        self._score_low = float(np.percentile(raw_norm, 5))
        self._score_high = float(np.percentile(raw_norm, 99.5)) + 1e-6
        return self

    def _raw_elbo_score(self, Xs: np.ndarray) -> np.ndarray:
        import torch

        assert self._net is not None
        self._net.eval()  # type: ignore[attr-defined]
        with torch.no_grad():
            bx = torch.from_numpy(Xs.astype(np.float32))
            recon, mu, logvar = self._net(bx)  # type: ignore[operator]
            recon_err = torch.mean((recon - bx) ** 2, dim=1)
            kl = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1)
            score = recon_err + self.beta_kl * kl
        return score.numpy().astype(np.float64)

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        if self._net is None:
            raise RuntimeError("VAEFraudDetector must be fitted before anomaly_score.")
        Xs = self._scaler.transform(X).astype(np.float32)
        raw = self._raw_elbo_score(Xs)
        norm = (raw - self._score_low) / (self._score_high - self._score_low)
        return np.clip(norm, 0.0, 1.0)
