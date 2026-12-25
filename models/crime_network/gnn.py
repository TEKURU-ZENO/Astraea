"""PyTorch Geometric GNNs for Engine 02: GraphSAGE, GATv2, and Temporal Graph Network (TGN)."""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler

from knowledge.graph_features.extractor import GraphFeatureSnapshot


def _build_edge_time_encoding(
    edge_timestamps: np.ndarray,
    as_of_ts: float,
    dim: int = 8,
) -> np.ndarray:
    """Cosine/sine Bochner temporal encoding Phi(as_of - t_e) for temporal message passing."""
    if len(edge_timestamps) == 0:
        return np.zeros((0, dim), dtype=np.float32)
    delta_hours = np.maximum(0.0, (as_of_ts - edge_timestamps) / 3600.0)
    log_dt = np.log1p(delta_hours)[:, None]
    freqs = np.geomspace(0.05, 2.0, num=dim // 2)[None, :]
    angles = log_dt * freqs
    return np.concatenate([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)


class _BasePyGNodeClassifier:
    """Shared training & inference harness for inductive PyG node classifiers."""

    def __init__(
        self,
        name: str,
        hidden_dim: int = 32,
        epochs: int = 60,
        lr: float = 5e-3,
        seed: int = 42,
    ) -> None:
        self.name = name
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self._scaler = StandardScaler()
        self._net: object | None = None

    def _build_net(self, in_dim: int, edge_dim: int) -> object:
        raise NotImplementedError

    def _prepare_tensors(
        self,
        snap: GraphFeatureSnapshot,
        fit_scaler: bool,
        fit_mask: np.ndarray | None = None,
    ) -> tuple[object, object, object]:
        import torch

        if fit_scaler:
            ref = snap.node_features[fit_mask] if fit_mask is not None and np.any(fit_mask) else snap.node_features
            self._scaler.fit(ref)
        X = np.clip(self._scaler.transform(snap.node_features), -10.0, 10.0).astype(np.float32)
        x_t = torch.from_numpy(X)
        edge_index_t = torch.from_numpy(snap.edge_index.astype(np.int64))
        t_enc = _build_edge_time_encoding(snap.edge_timestamps, snap.as_of.timestamp(), dim=8)
        amt_feat = np.log1p(np.maximum(0.0, snap.edge_amounts))[:, None].astype(np.float32)
        edge_attr = np.concatenate([t_enc, amt_feat], axis=1) if len(snap.edge_timestamps) else np.zeros((0, 9), dtype=np.float32)
        edge_attr_t = torch.from_numpy(edge_attr)
        return x_t, edge_index_t, edge_attr_t

    def fit(
        self,
        snap: GraphFeatureSnapshot,
        labels: np.ndarray,
        train_mask: np.ndarray,
    ) -> _BasePyGNodeClassifier:
        import torch
        import torch.nn as nn

        torch.manual_seed(self.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        x_t, edge_index_t, edge_attr_t = self._prepare_tensors(
            snap, fit_scaler=True, fit_mask=train_mask
        )
        x_t = x_t.to(device)
        edge_index_t = edge_index_t.to(device)
        edge_attr_t = edge_attr_t.to(device)
        y_t = torch.from_numpy(np.asarray(labels, dtype=np.float32)).to(device)
        mask_t = torch.from_numpy(np.asarray(train_mask, dtype=bool)).to(device)

        net = self._build_net(in_dim=x_t.shape[1], edge_dim=edge_attr_t.shape[1]).to(device)  # type: ignore[attr-defined]
        y_tr = y_t[mask_t]
        n_pos = max(1.0, float(torch.sum(y_tr == 1.0).item()))
        n_neg = max(1.0, float(torch.sum(y_tr == 0.0).item()))
        pos_weight = torch.tensor([min(6.0, float(np.sqrt(n_neg / n_pos)))], dtype=torch.float32, device=device)

        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-3)

        net.train()
        for _ in range(self.epochs):
            logits = net(x_t, edge_index_t, edge_attr_t)
            loss = criterion(logits[mask_t], y_t[mask_t])
            opt.zero_grad()
            loss.backward()
            opt.step()

        self._net = net
        self._device = device
        return self

    def predict_proba(self, snap: GraphFeatureSnapshot) -> np.ndarray:
        import torch

        if self._net is None:
            raise RuntimeError(f"{self.name} must be fitted before predict_proba.")
        device = getattr(self, "_device", torch.device("cpu"))
        x_t, edge_index_t, edge_attr_t = self._prepare_tensors(snap, fit_scaler=False)
        x_t = x_t.to(device)
        edge_index_t = edge_index_t.to(device)
        edge_attr_t = edge_attr_t.to(device)
        self._net.eval()  # type: ignore[attr-defined]
        with torch.no_grad():
            logits = self._net(x_t, edge_index_t, edge_attr_t)  # type: ignore[operator]
            probs = torch.sigmoid(logits).detach().cpu().numpy().astype(np.float64)
        return np.clip(probs, 0.0, 1.0)


class GraphSAGEFraudDetector(_BasePyGNodeClassifier):
    """Inductive 2-layer PyTorch Geometric GraphSAGE node risk classifier."""

    def __init__(self, hidden_dim: int = 32, epochs: int = 60, lr: float = 5e-3, seed: int = 42) -> None:
        super().__init__(name="pyg_graphsage", hidden_dim=hidden_dim, epochs=epochs, lr=lr, seed=seed)

    def _build_net(self, in_dim: int, edge_dim: int) -> object:
        import torch
        import torch.nn as nn
        from torch_geometric.nn import SAGEConv

        class _SAGENet(nn.Module):
            def __init__(self, d_in: int, d_hid: int) -> None:
                super().__init__()
                self.in_proj = nn.Linear(d_in, d_hid)
                self.conv1 = SAGEConv(d_hid, d_hid)
                self.norm1 = nn.LayerNorm(d_hid)
                self.conv2 = SAGEConv(d_hid, d_hid)
                self.norm2 = nn.LayerNorm(d_hid)
                self.act = nn.SiLU()
                self.drop = nn.Dropout(0.2)
                self.head = nn.Linear(d_hid, 1)

            def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
                h0 = self.act(self.in_proj(x))
                h1 = self.drop(self.act(self.norm1(self.conv1(h0, edge_index) + h0)))
                h2 = self.act(self.norm2(self.conv2(h1, edge_index) + h1))
                return self.head(h2).squeeze(-1)

        return _SAGENet(in_dim, self.hidden_dim)


class GATFraudDetector(_BasePyGNodeClassifier):
    """Multi-head PyTorch Geometric GATv2 node risk classifier."""

    def __init__(self, hidden_dim: int = 24, epochs: int = 60, lr: float = 5e-3, seed: int = 42) -> None:
        super().__init__(name="pyg_gatv2", hidden_dim=hidden_dim, epochs=epochs, lr=lr, seed=seed)

    def _build_net(self, in_dim: int, edge_dim: int) -> object:
        import torch
        import torch.nn as nn
        from torch_geometric.nn import GATv2Conv

        class _GATNet(nn.Module):
            def __init__(self, d_in: int, d_hid: int) -> None:
                super().__init__()
                self.in_proj = nn.Linear(d_in, d_hid)
                self.conv1 = GATv2Conv(d_hid, d_hid, heads=2, concat=False, dropout=0.15)
                self.norm1 = nn.LayerNorm(d_hid)
                self.conv2 = GATv2Conv(d_hid, d_hid, heads=2, concat=False, dropout=0.15)
                self.norm2 = nn.LayerNorm(d_hid)
                self.act = nn.SiLU()
                self.drop = nn.Dropout(0.2)
                self.head = nn.Linear(d_hid, 1)

            def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
                h0 = self.act(self.in_proj(x))
                h1 = self.drop(self.act(self.norm1(self.conv1(h0, edge_index) + h0)))
                h2 = self.act(self.norm2(self.conv2(h1, edge_index) + h1))
                return self.head(h2).squeeze(-1)

        return _GATNet(in_dim, self.hidden_dim)


class TemporalGraphNetworkDetector(_BasePyGNodeClassifier):
    """TGN-inspired Temporal Graph Network combining Bochner time-encoded edge attention + GRU state update."""

    def __init__(self, hidden_dim: int = 32, epochs: int = 65, lr: float = 5e-3, seed: int = 42) -> None:
        super().__init__(name="pyg_temporal_graph_net", hidden_dim=hidden_dim, epochs=epochs, lr=lr, seed=seed)

    def _build_net(self, in_dim: int, edge_dim: int) -> object:
        import torch
        import torch.nn as nn
        from torch_geometric.nn import GATv2Conv

        class _TGNNet(nn.Module):
            def __init__(self, d_in: int, d_edge: int, d_hid: int) -> None:
                super().__init__()
                self.node_proj = nn.Linear(d_in, d_hid)
                self.norm0 = nn.LayerNorm(d_hid)
                self.tconv1 = GATv2Conv(d_hid, d_hid, heads=2, concat=False, edge_dim=d_edge, dropout=0.15)
                self.memory_gru = nn.GRUCell(d_hid, d_hid)
                self.norm1 = nn.LayerNorm(d_hid)
                self.tconv2 = GATv2Conv(d_hid, d_hid, heads=2, concat=False, edge_dim=d_edge, dropout=0.15)
                self.norm2 = nn.LayerNorm(d_hid)
                self.act = nn.SiLU()
                self.drop = nn.Dropout(0.2)
                self.head = nn.Linear(d_hid, 1)

            def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
                h0 = self.act(self.norm0(self.node_proj(x)))
                msg1 = self.drop(self.act(self.tconv1(h0, edge_index, edge_attr=edge_attr)))
                mem = self.norm1(self.memory_gru(msg1, h0) + h0)
                h2 = self.act(self.norm2(self.tconv2(mem, edge_index, edge_attr=edge_attr) + mem))
                return self.head(h2).squeeze(-1)

        return _TGNNet(in_dim, edge_dim, self.hidden_dim)
