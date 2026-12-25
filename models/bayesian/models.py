"""Bayesian & Probabilistic Models for Engine 07: Variational BNN, Deep Ensembles, MC Dropout, GP."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.preprocessing import StandardScaler


class UncertaintyDecomposedPredictions(BaseModel):
    mean_prob: list[float]
    epistemic_std: list[float]
    aleatoric_std: list[float]
    bald_mutual_info: list[float]
    total_entropy: list[float]


def decompose_binary_ensemble(member_probs: np.ndarray) -> dict[str, np.ndarray]:
    """Exact information-theoretic & variance decomposition across M posterior draws (M, N).

    - Mean predictive probability: p_bar = E_theta[p(y=1 | x, theta)]
    - Epistemic std: std_theta(p)
    - Aleatoric std: sqrt(E_theta[p*(1-p)])
    - Predictive entropy: H(p_bar)
    - BALD epistemic mutual information: I(y; theta | x, D) = H(p_bar) - E_theta[H(p)]
    """
    P = np.clip(np.asarray(member_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    p_bar = np.mean(P, axis=0)
    epi_std = np.std(P, axis=0)
    alea_var = np.mean(P * (1.0 - P), axis=0)
    alea_std = np.sqrt(np.maximum(0.0, alea_var))

    def _bin_entropy(q: np.ndarray) -> np.ndarray:
        return -(q * np.log(q) + (1.0 - q) * np.log(1.0 - q))

    h_total = _bin_entropy(p_bar)
    h_expected = np.mean(_bin_entropy(P), axis=0)
    bald = np.maximum(0.0, h_total - h_expected)
    return {
        "mean_prob": p_bar,
        "epistemic_std": epi_std,
        "aleatoric_std": alea_std,
        "total_entropy": h_total,
        "bald_mi": bald,
    }


class VariationalBNNClassifier:
    """PyTorch Bayes-by-Backprop Variational Bayesian Neural Network with Gaussian weight posteriors."""

    def __init__(
        self,
        hidden_dim: int = 32,
        epochs: int = 30,
        lr: float = 5e-3,
        kl_weight: float = 1e-3,
        n_mc_samples: int = 25,
        seed: int = 42,
    ) -> None:
        self.name = "variational_bnn"
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr
        self.kl_weight = kl_weight
        self.n_mc_samples = n_mc_samples
        self.seed = seed
        self._scaler = StandardScaler()
        self._net: object | None = None
        self._device: object | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> VariationalBNNClassifier:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        torch.manual_seed(self.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        Xs = np.clip(self._scaler.fit_transform(X), -8.0, 8.0).astype(np.float32)
        yt = np.asarray(y, dtype=np.float32)

        class _BayesLinear(nn.Module):
            def __init__(self, in_f: int, out_f: int) -> None:
                super().__init__()
                self.w_mu = nn.Parameter(torch.empty(out_f, in_f).normal_(0.0, 0.1))
                self.w_rho = nn.Parameter(torch.full((out_f, in_f), -3.0))
                self.b_mu = nn.Parameter(torch.zeros(out_f))
                self.b_rho = nn.Parameter(torch.full((out_f,), -3.0))

            def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                w_sigma = F.softplus(self.w_rho) + 1e-5
                b_sigma = F.softplus(self.b_rho) + 1e-5
                w = self.w_mu + w_sigma * torch.randn_like(w_sigma)
                b = self.b_mu + b_sigma * torch.randn_like(b_sigma)
                # KL(N(mu, sigma^2) || N(0, 1))
                kl_w = 0.5 * torch.sum(w_sigma.pow(2) + self.w_mu.pow(2) - 1.0 - 2.0 * torch.log(w_sigma))
                kl_b = 0.5 * torch.sum(b_sigma.pow(2) + self.b_mu.pow(2) - 1.0 - 2.0 * torch.log(b_sigma))
                return F.linear(x, w, b), kl_w + kl_b

        class _BNN(nn.Module):
            def __init__(self, d_in: int, d_hid: int) -> None:
                super().__init__()
                self.l1 = _BayesLinear(d_in, d_hid)
                self.l2 = _BayesLinear(d_hid, d_hid)
                self.out = _BayesLinear(d_hid, 1)

            def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                h, kl1 = self.l1(x)
                h = F.silu(h)
                h, kl2 = self.l2(h)
                h = F.silu(h)
                logits, kl3 = self.out(h)
                return logits.squeeze(-1), kl1 + kl2 + kl3

        net = _BNN(Xs.shape[1], self.hidden_dim).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        tx = torch.from_numpy(Xs).to(device)
        ty = torch.from_numpy(yt).to(device)
        n = len(Xs)
        batch_size = min(512, max(32, n))

        net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n, device=device)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                logits, kl = net(tx[idx])
                nll = F.binary_cross_entropy_with_logits(logits, ty[idx])
                loss = nll + self.kl_weight * (kl / float(n))
                opt.zero_grad()
                loss.backward()
                opt.step()

        self._net = net
        self._device = device
        return self

    def predict_decomposed(self, X: np.ndarray) -> dict[str, np.ndarray]:
        import torch

        if self._net is None:
            raise RuntimeError("VariationalBNNClassifier must be fitted first.")
        Xs = np.clip(self._scaler.transform(X), -8.0, 8.0).astype(np.float32)
        tx = torch.from_numpy(Xs).to(self._device)
        samples = []
        with torch.no_grad():
            for _ in range(self.n_mc_samples):
                logits, _ = self._net(tx)  # type: ignore[operator]
                samples.append(torch.sigmoid(logits).detach().cpu().numpy())
        return decompose_binary_ensemble(np.stack(samples, axis=0))


class MCDropoutClassifier:
    """PyTorch Monte Carlo Dropout classifier estimating epistemic uncertainty at inference."""

    def __init__(
        self,
        hidden_dim: int = 48,
        dropout_p: float = 0.20,
        epochs: int = 25,
        lr: float = 4e-3,
        n_mc_samples: int = 25,
        seed: int = 42,
    ) -> None:
        self.name = "mc_dropout_mlp"
        self.hidden_dim = hidden_dim
        self.dropout_p = dropout_p
        self.epochs = epochs
        self.lr = lr
        self.n_mc_samples = n_mc_samples
        self.seed = seed
        self._scaler = StandardScaler()
        self._net: object | None = None
        self._device: object | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> MCDropoutClassifier:
        import torch
        import torch.nn as nn

        torch.manual_seed(self.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        Xs = np.clip(self._scaler.fit_transform(X), -8.0, 8.0).astype(np.float32)
        yt = np.asarray(y, dtype=np.float32)

        net = nn.Sequential(
            nn.Linear(Xs.shape[1], self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(self.hidden_dim, 1),
        ).to(device)

        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-3)
        criterion = nn.BCEWithLogitsLoss()
        tx = torch.from_numpy(Xs).to(device)
        ty = torch.from_numpy(yt).to(device)
        n = len(Xs)
        batch_size = min(512, max(32, n))

        net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n, device=device)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                loss = criterion(net(tx[idx]).squeeze(-1), ty[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()

        self._net = net
        self._device = device
        return self

    def predict_decomposed(self, X: np.ndarray) -> dict[str, np.ndarray]:
        import torch

        if self._net is None:
            raise RuntimeError("MCDropoutClassifier must be fitted first.")
        Xs = np.clip(self._scaler.transform(X), -8.0, 8.0).astype(np.float32)
        tx = torch.from_numpy(Xs).to(self._device)
        # Keep dropout active for stochastic MC passes
        self._net.train()  # type: ignore[attr-defined]
        samples = []
        with torch.no_grad():
            for _ in range(self.n_mc_samples):
                logits = self._net(tx).squeeze(-1)  # type: ignore[operator]
                samples.append(torch.sigmoid(logits).detach().cpu().numpy())
        return decompose_binary_ensemble(np.stack(samples, axis=0))


class DeepEnsembleClassifier:
    """Lakshminarayanan et al. Deep Ensemble of M independently initialized + bootstrapped MLPs
    with post-hoc temperature scaling calibration on a held-out calibration split.
    """

    def __init__(
        self,
        n_members: int = 5,
        hidden_dim: int = 48,
        epochs: int = 22,
        lr: float = 4e-3,
        seed: int = 42,
    ) -> None:
        self.name = f"deep_ensemble_m{n_members}"
        self.n_members = n_members
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self._scaler = StandardScaler()
        self._members: list[object] = []
        self._device: object | None = None
        self.temperature: float = 1.0

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_cal: np.ndarray | None = None,
        y_cal: np.ndarray | None = None,
    ) -> DeepEnsembleClassifier:
        import torch
        import torch.nn as nn
        from scipy.optimize import minimize_scalar

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        Xs = np.clip(self._scaler.fit_transform(X), -8.0, 8.0).astype(np.float32)
        yt = np.asarray(y, dtype=np.float32)
        n = len(Xs)
        batch_size = min(512, max(32, n))

        self._members = []
        rng = np.random.default_rng(self.seed)
        for m in range(self.n_members):
            torch.manual_seed(self.seed + 101 * m)
            net = nn.Sequential(
                nn.Linear(Xs.shape[1], self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.SiLU(),
                nn.Dropout(0.10),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.SiLU(),
                nn.Linear(self.hidden_dim, 1),
            ).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-3)
            criterion = nn.BCEWithLogitsLoss()

            # Bootstrap subsample per member for genuine epistemic diversity
            boot = rng.integers(0, n, size=n)
            tx = torch.from_numpy(Xs[boot]).to(device)
            ty = torch.from_numpy(yt[boot]).to(device)

            net.train()
            for _ in range(self.epochs):
                perm = torch.randperm(n, device=device)
                for start in range(0, n, batch_size):
                    idx = perm[start : start + batch_size]
                    loss = criterion(net(tx[idx]).squeeze(-1), ty[idx])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            net.eval()
            self._members.append(net)

        self._device = device

        # Temperature scaling on calibration split minimizing NLL
        if X_cal is not None and y_cal is not None and len(np.unique(y_cal)) == 2:
            raw_logits = self._predict_member_logits(X_cal)
            mean_logit = np.mean(raw_logits, axis=0)
            yc = np.asarray(y_cal, dtype=np.float64)

            def _nll(temp: float) -> float:
                p = 1.0 / (1.0 + np.exp(-np.clip(mean_logit / temp, -20.0, 20.0)))
                p = np.clip(p, 1e-7, 1.0 - 1e-7)
                return float(-np.mean(yc * np.log(p) + (1.0 - yc) * np.log(1.0 - p)))

            res = minimize_scalar(_nll, bounds=(0.25, 5.0), method="bounded")
            self.temperature = float(res.x)
        return self

    def _predict_member_logits(self, X: np.ndarray) -> np.ndarray:
        import torch

        Xs = np.clip(self._scaler.transform(X), -8.0, 8.0).astype(np.float32)
        tx = torch.from_numpy(Xs).to(self._device)
        out = []
        with torch.no_grad():
            for net in self._members:
                net.eval()  # type: ignore[attr-defined]
                out.append(net(tx).squeeze(-1).detach().cpu().numpy().astype(np.float64))  # type: ignore[operator]
        return np.stack(out, axis=0)

    def predict_decomposed(self, X: np.ndarray) -> dict[str, np.ndarray]:
        if not self._members:
            raise RuntimeError("DeepEnsembleClassifier must be fitted first.")
        logits = self._predict_member_logits(X) / self.temperature
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
        return decompose_binary_ensemble(probs)


class GaussianProcessRiskModel:
    """Exact Gaussian Process regressor with RBF + WhiteKernel separating epistemic & aleatoric std."""

    def __init__(self, max_train_points: int = 400, seed: int = 42) -> None:
        self.name = "gaussian_process_risk"
        self.max_train_points = max_train_points
        self.seed = seed
        self._scaler = StandardScaler()
        kernel = ConstantKernel(1.0) * RBF(length_scale=1.5) + WhiteKernel(noise_level=0.05)
        self._gp = GaussianProcessRegressor(
            kernel=kernel, normalize_y=True, n_restarts_optimizer=1, random_state=seed
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> GaussianProcessRiskModel:
        rng = np.random.default_rng(self.seed)
        if len(X) > self.max_train_points:
            idx = rng.choice(len(X), size=self.max_train_points, replace=False)
            X_sub, y_sub = X[idx], y[idx]
        else:
            X_sub, y_sub = X, y
        Xs = np.clip(self._scaler.fit_transform(X_sub), -8.0, 8.0)
        self._gp.fit(Xs, np.asarray(y_sub, dtype=np.float64))
        return self

    def predict_with_std(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Xs = np.clip(self._scaler.transform(X), -8.0, 8.0)
        mean, std = self._gp.predict(Xs, return_std=True)
        return np.asarray(mean, dtype=np.float64), np.asarray(std, dtype=np.float64)
