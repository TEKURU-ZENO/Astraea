"""Multimodal Financial Encoders for Engine 11 (AFFM): Temporal, Graph, Tabular, and Document."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class TabularFinancialEncoder(nn.Module):
    """Residual feature-gated encoder mapping structured tabular financial attributes -> d_model."""

    def __init__(self, in_dim: int, d_model: int = 64, dropout: float = 0.15) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(torch.nn.functional.silu(self.in_proj(x)))
        return self.norm2(h + self.ffn(h))


class TemporalSequenceEncoder(nn.Module):
    """Causal Temporal Transformer encoding transaction/repayment sequences (B, L, D_seq) -> d_model."""

    def __init__(
        self,
        in_dim: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        max_len: int = 64,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.input_proj = nn.Linear(in_dim, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        # x_seq: (B, L, D_seq)
        seq_len = x_seq.size(1)
        h = self.input_proj(x_seq) + self.pos_emb[:, :seq_len, :]
        # Strict causal mask prevents position t from attending to future position > t
        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), device=x_seq.device, dtype=torch.bool), diagonal=1
        )
        h = self.transformer(h, mask=causal_mask)
        # Pool last timestep + mean trajectory representation
        pooled = 0.65 * h[:, -1, :] + 0.35 * h.mean(dim=1)
        return self.out_norm(pooled)


class HeterogeneousGraphEncoder(nn.Module):
    """PyTorch Geometric GATv2 residual encoder mapping entity graph neighborhoods -> d_model."""

    def __init__(self, in_dim: int, d_model: int = 64, dropout: float = 0.15) -> None:
        super().__init__()
        from torch_geometric.nn import GATv2Conv

        self.in_proj = nn.Linear(in_dim, d_model)
        self.conv1 = GATv2Conv(d_model, d_model, heads=2, concat=False, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.conv2 = GATv2Conv(d_model, d_model, heads=2, concat=False, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h0 = self.act(self.in_proj(x))
        if edge_index.numel() == 0:
            return self.norm2(h0)
        h1 = self.drop(self.act(self.norm1(self.conv1(h0, edge_index) + h0)))
        h2 = self.act(self.norm2(self.conv2(h1, edge_index) + h1))
        return h2


class FinancialDocumentEncoder(nn.Module):
    """Lightweight hashed-bag/embedding encoder for financial statement & disclosure vectors -> d_model."""

    def __init__(self, in_dim: int = 32, d_model: int = 64, dropout: float = 0.15) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, x_doc: torch.Tensor) -> torch.Tensor:
        return self.net(x_doc)


def hash_financial_texts(texts: list[str], dim: int = 32) -> torch.Tensor:
    """Deterministic zero-dependency feature-hashing vectorizer for financial narrative disclosures."""
    import hashlib

    mat = torch.zeros((len(texts), dim), dtype=torch.float32)
    for row_idx, txt in enumerate(texts):
        tokens = txt.lower().split()
        if not tokens:
            continue
        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest()
            h_int = int.from_bytes(digest, "little")
            bucket = h_int % dim
            sign = 1.0 if ((h_int >> 31) & 1) == 0 else -1.0
            mat[row_idx, bucket] += sign
        norm = torch.norm(mat[row_idx], p=2)
        if norm > 1e-6:
            mat[row_idx] /= math.sqrt(len(tokens)) + 1e-6
    return mat
