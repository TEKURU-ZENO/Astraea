"""Published Temporal & Static Graph Baselines for Engine 02 (Weber 2019 GCN, Pareja 2020 EvolveGCN-H/O, Xu 2020 TGAT)
plus ASTRAEA Shift-Adaptive Hybrid Temporal-Graph + Group-DRO model.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.isotonic import IsotonicRegression
from torch_geometric.nn import GATConv, GCNConv

from astraea.reproducibility import seed_everything


def _causal_scaler_fit_transform(X: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = np.mean(X[mask], axis=0, keepdims=True)
    sd = np.where(np.std(X[mask], axis=0, keepdims=True) < 1e-6, 1.0, np.std(X[mask], axis=0, keepdims=True))
    return np.clip((X - mu) / sd, -10.0, 10.0), mu, sd


def _causal_per_timestep_standardize(X: np.ndarray, time_steps: np.ndarray, alpha: float = 0.65) -> np.ndarray:
    """Strictly causal test-time feature standardization (AdaBN-style) using ONLY unlabeled nodes within each step t."""
    X_out = np.asarray(X, dtype=np.float32).copy()
    global_mu = np.mean(X_out, axis=0, keepdims=True)
    global_sd = np.where(np.std(X_out, axis=0, keepdims=True) < 1e-6, 1.0, np.std(X_out, axis=0, keepdims=True))
    for t in np.unique(time_steps):
        m = time_steps == t
        if int(np.sum(m)) < 15:
            continue
        t_mu = np.mean(X_out[m], axis=0, keepdims=True)
        t_sd = np.where(np.std(X_out[m], axis=0, keepdims=True) < 1e-6, 1.0, np.std(X_out[m], axis=0, keepdims=True))
        blended_mu = alpha * t_mu + (1.0 - alpha) * global_mu
        blended_sd = alpha * t_sd + (1.0 - alpha) * global_sd
        X_out[m] = np.clip((X_out[m] - blended_mu) / blended_sd, -8.0, 8.0)
    return X_out


def compute_causal_graph_augmented_features(
    X: np.ndarray,
    edge_index: np.ndarray,
    time_steps: np.ndarray,
    adapt_per_timestep: bool = False,
) -> np.ndarray:
    """Build strictly causal structural + 1-hop/2-hop neighborhood summary features within each timestep."""
    n, d = X.shape
    X_base = _causal_per_timestep_standardize(X, time_steps) if adapt_per_timestep else np.asarray(X, dtype=np.float32)

    src = edge_index[0]
    dst = edge_index[1]
    # Enforce strictly causal edges: only edges where time_steps[u] <= time_steps[v]
    causal_e = time_steps[src] <= time_steps[dst]
    src = src[causal_e]
    dst = dst[causal_e]

    in_deg = np.bincount(dst, minlength=n).astype(np.float32)
    out_deg = np.bincount(src, minlength=n).astype(np.float32)

    # 1-hop incoming & outgoing neighbor mean on top-24 most informative local features (plus global norm)
    k = min(24, d)
    Xk = X_base[:, :k]
    in_sum = np.zeros((n, k), dtype=np.float32)
    out_sum = np.zeros((n, k), dtype=np.float32)
    np.add.at(in_sum, dst, Xk[src])
    np.add.at(out_sum, src, Xk[dst])
    in_mean = in_sum / np.maximum(1.0, in_deg[:, None])
    out_mean = out_sum / np.maximum(1.0, out_deg[:, None])

    # 2-hop structural neighbor degree + feature contrast (node - neighbor mean)
    in_deg_nbr = np.zeros(n, dtype=np.float32)
    out_deg_nbr = np.zeros(n, dtype=np.float32)
    np.add.at(in_deg_nbr, dst, out_deg[src])
    np.add.at(out_deg_nbr, src, in_deg[dst])
    in_deg_nbr /= np.maximum(1.0, in_deg)
    out_deg_nbr /= np.maximum(1.0, out_deg)

    contrast = Xk - 0.5 * (in_mean + out_mean)
    deg_feats = np.column_stack(
        [
            np.log1p(in_deg),
            np.log1p(out_deg),
            np.log1p(in_deg_nbr),
            np.log1p(out_deg_nbr),
            (out_deg - in_deg) / np.maximum(1.0, out_deg + in_deg),
        ]
    ).astype(np.float32)
    return np.hstack([X_base, deg_feats, in_mean, out_mean, contrast]).astype(np.float32)


class _GCNNet(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 64, dropout: float = 0.25) -> None:
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.skip = nn.Linear(in_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.norm1(self.conv1(x, edge_index)))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.relu(self.norm2(self.conv2(h, edge_index)) + self.skip(x))
        return self.head(h).squeeze(-1)


class _GATNet(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 32, heads: int = 2, dropout: float = 0.25) -> None:
        super().__init__()
        self.conv1 = GATConv(in_dim, hidden_dim, heads=heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(hidden_dim * heads)
        self.conv2 = GATConv(hidden_dim * heads, hidden_dim, heads=1, dropout=dropout)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.skip = nn.Linear(in_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = F.elu(self.norm1(self.conv1(x, edge_index)))
        h = F.elu(self.norm2(self.conv2(h, edge_index)) + self.skip(x))
        return self.head(h).squeeze(-1)


class _TGATNet(nn.Module):
    """Xu et al. (2020) TGAT with Bochner harmonic Fourier time encoding concatenated into attention."""

    def __init__(self, in_dim: int, hidden_dim: int = 48, time_dim: int = 16, dropout: float = 0.2) -> None:
        super().__init__()
        self.time_freqs = nn.Parameter(torch.linspace(0.05, 2.0, time_dim // 2))
        self.time_phase = nn.Parameter(torch.zeros(time_dim // 2))
        self.in_proj = nn.Linear(in_dim + time_dim, hidden_dim)
        self.conv1 = GATConv(hidden_dim, hidden_dim // 2, heads=2, dropout=dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv2 = GATConv(hidden_dim, hidden_dim, heads=1, dropout=dropout)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)

    def _time_encode(self, t: torch.Tensor) -> torch.Tensor:
        ang = t.unsqueeze(-1) * self.time_freqs.unsqueeze(0) + self.time_phase.unsqueeze(0)
        return torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1) / math.sqrt(ang.shape[-1])

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, node_times: torch.Tensor) -> torch.Tensor:
        t_enc = self._time_encode(node_times)
        h0 = F.gelu(self.in_proj(torch.cat([x, t_enc], dim=-1)))
        h1 = F.gelu(self.norm1(self.conv1(h0, edge_index)) + h0)
        h2 = F.gelu(self.norm2(self.conv2(h1, edge_index)) + h1)
        return self.head(h2).squeeze(-1)


class _EvolveGCNNet(nn.Module):
    """Pareja et al. (2020) EvolveGCN-H (GRU-evolved weights conditioned on pooled node summaries)
    and EvolveGCN-O (LSTM-evolved weights purely from recurrent weight state across timesteps).
    """

    def __init__(self, in_dim: int, hidden_dim: int = 48, variant: str = "H") -> None:
        super().__init__()
        self.variant = variant.upper()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.norm_in = nn.LayerNorm(hidden_dim)
        self.hidden_dim = hidden_dim
        self.w0 = nn.Parameter(torch.empty(hidden_dim, hidden_dim))
        nn.init.xavier_uniform_(self.w0)
        if self.variant == "H":
            # GRUCell takes per-timestep pooled node representation summary (dim=hidden_dim) per column
            self.rnn_h = nn.GRUCell(hidden_dim, hidden_dim)
        else:
            # EvolveGCN-O evolves weight matrix rows via LSTMCell without node feature input
            self.rnn_o = nn.LSTMCell(hidden_dim, hidden_dim)
        self.norm_out = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        node_times: torch.Tensor,
    ) -> torch.Tensor:
        h_in = F.relu(self.norm_in(self.in_proj(x)))
        n = h_in.shape[0]
        # Normalized adjacency message aggregation (A_hat * H_in)
        src, dst = edge_index[0], edge_index[1]
        deg = torch.bincount(dst, minlength=n).float().clamp(min=1.0)
        agg = torch.zeros_like(h_in)
        agg.index_add_(0, dst, h_in[src])
        agg = (agg + h_in) / (deg.unsqueeze(-1) + 1.0)

        logits = torch.zeros(n, device=x.device)
        W = self.w0
        c_state = torch.zeros_like(W)
        uniq_t = torch.unique(node_times, sorted=True)
        for t_val in uniq_t:
            m = node_times == t_val
            if not torch.any(m):
                continue
            ht = agg[m]
            if self.variant == "H":
                # Summarize top-active timestep node embeddings into hidden_dim x hidden_dim summary
                summary = ht.mean(dim=0, keepdim=True).expand(self.hidden_dim, self.hidden_dim)
                W = self.rnn_h(summary, W)
            else:
                W, c_state = self.rnn_o(W, (W, c_state))
            out_t = F.relu(self.norm_out(ht @ W) + h_in[m])
            logits[m] = self.head(out_t).squeeze(-1)
        return logits


class PyGPublishedDetector:
    """Unified trainer for GCN (Weber 2019), GAT (Velickovic 2018), EvolveGCN-H/O (Pareja 2020), and TGAT (Xu 2020)."""

    def __init__(
        self,
        arch: str,
        hidden_dim: int = 48,
        epochs: int = 60,
        lr: float = 4e-3,
        seed: int = 42,
        adapt_per_timestep: bool = False,
        use_group_dro: bool = False,
    ) -> None:
        self.arch = arch.lower()
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.adapt_per_timestep = adapt_per_timestep
        self.use_group_dro = use_group_dro
        self._model: nn.Module | None = None
        self._mu: np.ndarray | None = None
        self._sd: np.ndarray | None = None
        self._iso: IsotonicRegression | None = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _build_model(self, in_dim: int) -> nn.Module:
        if self.arch == "gcn":
            return _GCNNet(in_dim, hidden_dim=self.hidden_dim)
        if self.arch == "gat":
            return _GATNet(in_dim, hidden_dim=max(24, self.hidden_dim // 2))
        if self.arch == "tgat":
            return _TGATNet(in_dim, hidden_dim=self.hidden_dim)
        if self.arch == "evolvegcn_h":
            return _EvolveGCNNet(in_dim, hidden_dim=self.hidden_dim, variant="H")
        if self.arch == "evolvegcn_o":
            return _EvolveGCNNet(in_dim, hidden_dim=self.hidden_dim, variant="O")
        raise ValueError(f"Unknown published graph arch: {self.arch}")

    def _prep_features(self, X: np.ndarray, time_steps: np.ndarray, fit_mask: np.ndarray | None = None) -> np.ndarray:
        if self.adapt_per_timestep:
            return _causal_per_timestep_standardize(X, time_steps)
        if fit_mask is not None:
            Xs, self._mu, self._sd = _causal_scaler_fit_transform(X, fit_mask)
            return Xs.astype(np.float32)
        assert self._mu is not None and self._sd is not None
        return np.clip((X - self._mu) / self._sd, -10.0, 10.0).astype(np.float32)

    def _forward(self, x_t: torch.Tensor, ei_t: torch.Tensor, nt_t: torch.Tensor) -> torch.Tensor:
        assert self._model is not None
        if self.arch in ("gcn", "gat"):
            return self._model(x_t, ei_t)
        return self._model(x_t, ei_t, nt_t)

    def fit(
        self,
        snapshot: Any,
        labels: np.ndarray,
        train_mask: np.ndarray,
        time_steps: np.ndarray,
        val_mask: np.ndarray | None = None,
    ) -> PyGPublishedDetector:
        seed_everything(self.seed, include_torch=True)
        X_s = self._prep_features(snapshot.node_features, time_steps, fit_mask=train_mask)
        x_t = torch.tensor(X_s, dtype=torch.float32, device=self._device)
        ei_t = torch.tensor(snapshot.edge_index, dtype=torch.long, device=self._device)
        nt_t = torch.tensor(time_steps.astype(np.float32), dtype=torch.float32, device=self._device)
        y_t = torch.tensor(np.where(labels == 1, 1.0, 0.0), dtype=torch.float32, device=self._device)
        tr_t = torch.tensor(train_mask, dtype=torch.bool, device=self._device)

        n_pos = max(1.0, float(np.sum(labels[train_mask] == 1)))
        n_neg = max(1.0, float(np.sum(labels[train_mask] == 0)))
        pw = torch.tensor([min(8.0, math.sqrt(n_neg / n_pos))], dtype=torch.float32, device=self._device)
        crit_none = nn.BCEWithLogitsLoss(pos_weight=pw, reduction="none")

        self._model = self._build_model(X_s.shape[1]).to(self._device)
        opt = torch.optim.AdamW(self._model.parameters(), lr=self.lr, weight_decay=2e-4)

        uniq_train_steps = np.unique(time_steps[train_mask])
        q_weights = np.ones(len(uniq_train_steps), dtype=np.float64) / max(1, len(uniq_train_steps))
        step_masks = [
            torch.tensor(train_mask & (time_steps == st), dtype=torch.bool, device=self._device)
            for st in uniq_train_steps
        ]

        self._model.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            logits = self._forward(x_t, ei_t, nt_t)
            if self.use_group_dro and len(step_masks) > 1:
                g_losses = []
                for sm in step_masks:
                    if torch.any(sm):
                        g_losses.append(crit_none(logits[sm], y_t[sm]).mean())
                    else:
                        g_losses.append(torch.tensor(0.0, device=self._device))
                gl_np = np.array([float(g.detach().cpu()) for g in g_losses])
                q_weights *= np.exp(0.08 * np.clip(gl_np, 0.0, 5.0))
                q_weights /= np.sum(q_weights)
                loss = sum(float(w) * g for w, g in zip(q_weights, g_losses))
            else:
                loss = crit_none(logits[tr_t], y_t[tr_t]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self._model.parameters(), 2.0)
            opt.step()

        if val_mask is not None and int(np.sum(val_mask)) > 10 and len(np.unique(labels[val_mask])) == 2:
            raw_val = self._predict_raw(snapshot, time_steps)[val_mask]
            self._iso = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip")
            self._iso.fit(raw_val, (labels[val_mask] == 1).astype(np.float64))
        return self

    def _predict_raw(self, snapshot: Any, time_steps: np.ndarray) -> np.ndarray:
        assert self._model is not None
        X_s = self._prep_features(snapshot.node_features, time_steps, fit_mask=None)
        x_t = torch.tensor(X_s, dtype=torch.float32, device=self._device)
        ei_t = torch.tensor(snapshot.edge_index, dtype=torch.long, device=self._device)
        nt_t = torch.tensor(time_steps.astype(np.float32), dtype=torch.float32, device=self._device)
        self._model.eval()
        with torch.no_grad():
            probs = torch.sigmoid(self._forward(x_t, ei_t, nt_t)).cpu().numpy()
        return np.clip(probs, 1e-6, 1.0 - 1e-6)

    def predict_proba(self, snapshot: Any, time_steps: np.ndarray) -> np.ndarray:
        raw = self._predict_raw(snapshot, time_steps)
        if self._iso is not None:
            return np.clip(self._iso.predict(raw), 1e-6, 1.0 - 1e-6)
        return raw
