"""Causal Transaction Sequence Model (PyTorch 1D Temporal Convolutional Network)."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Sequence

import numpy as np
from sklearn.preprocessing import StandardScaler


def build_causal_account_sequences(
    X: np.ndarray,
    account_ids: Sequence[str],
    seq_len: int = 6,
) -> np.ndarray:
    """Build strictly causal rolling account histories (N, seq_len, D) assuming chronological X."""
    n, d = X.shape
    seqs = np.zeros((n, seq_len, d), dtype=np.float32)
    histories: dict[str, deque[np.ndarray]] = defaultdict(lambda: deque(maxlen=seq_len))

    for i in range(n):
        acct = account_ids[i]
        hist = histories[acct]
        hist.append(X[i])
        arr = np.asarray(hist, dtype=np.float32)
        seqs[i, -len(arr) :, :] = arr
    return seqs


class TemporalConvFraudModel:
    """Causal 1D-TCN operating on per-account transaction sequences (N, L, D)."""

    def __init__(
        self,
        seq_len: int = 6,
        hidden_dim: int = 32,
        epochs: int = 16,
        lr: float = 3e-3,
        seed: int = 42,
    ) -> None:
        self.name = "temporal_conv_sequence"
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self._scaler = StandardScaler()
        self._net: object | None = None

    def fit(self, X_seq: np.ndarray, y: np.ndarray) -> TemporalConvFraudModel:
        import torch
        import torch.nn as nn

        torch.manual_seed(self.seed)
        n, length, d = X_seq.shape
        flat = self._scaler.fit_transform(X_seq.reshape(-1, d)).reshape(n, length, d).astype(np.float32)
        yt = np.asarray(y, dtype=np.float32)

        class _CausalTCN(nn.Module):
            def __init__(self, d_in: int, d_hid: int) -> None:
                super().__init__()
                self.conv1 = nn.Conv1d(d_in, d_hid, kernel_size=3, padding=2)
                self.conv2 = nn.Conv1d(d_hid, d_hid, kernel_size=3, padding=2)
                self.act = nn.SiLU()
                self.head = nn.Linear(d_hid, 1)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                # x: (B, L, D) -> (B, D, L)
                h = x.transpose(1, 2)
                h = self.act(self.conv1(h)[:, :, : x.size(1)])
                h = self.act(self.conv2(h)[:, :, : x.size(1)])
                last = h[:, :, -1]
                return self.head(last).squeeze(-1)

        net = _CausalTCN(d, self.hidden_dim)
        n_pos = max(1.0, float(np.sum(yt == 1.0)))
        n_neg = max(1.0, float(np.sum(yt == 0.0)))
        pos_weight = torch.tensor([min(30.0, n_neg / n_pos)], dtype=torch.float32)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=1e-4)

        tx = torch.from_numpy(flat)
        ty = torch.from_numpy(yt)
        batch_size = min(256, max(16, n))

        net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                logits = net(tx[idx])
                loss = criterion(logits, ty[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()

        self._net = net
        return self

    def predict_proba(self, X_seq: np.ndarray) -> np.ndarray:
        import torch

        if self._net is None:
            raise RuntimeError("TemporalConvFraudModel must be fitted before predict_proba.")
        n, length, d = X_seq.shape
        flat = self._scaler.transform(X_seq.reshape(-1, d)).reshape(n, length, d).astype(np.float32)
        self._net.eval()  # type: ignore[attr-defined]
        with torch.no_grad():
            logits = self._net(torch.from_numpy(flat))  # type: ignore[operator]
            probs = torch.sigmoid(logits).numpy().astype(np.float64)
        return np.clip(probs, 0.0, 1.0)
