"""ASTRAEA Financial Foundation Model (AFFM): Cross-Modal Fusion, Probabilistic Bottleneck & Heads."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.foundation_model.encoders import (
    FinancialDocumentEncoder,
    HeterogeneousGraphEncoder,
    TabularFinancialEncoder,
    TemporalSequenceEncoder,
)


@dataclass
class AFFMOutput:
    """Structured multimodal forward output with shared representation & probabilistic uncertainty."""

    z_mu: torch.Tensor  # (B, d_model) deterministic mean representation
    z_logvar: torch.Tensor  # (B, d_model) log-variance for epistemic/latent uncertainty
    z_sample: torch.Tensor  # (B, d_model) reparameterized sample
    latent_uncertainty: torch.Tensor  # (B,) scalar mean latent std per entity
    modality_embeddings: dict[str, torch.Tensor]
    task_logits: dict[str, torch.Tensor]
    reconstructed_tabular: torch.Tensor | None = None


class CrossModalAlignmentFusion(nn.Module):
    """Modality-masked multi-head cross-modal attention fusing arbitrary subsets of financial inputs."""

    MODALITY_ORDER = ("tabular", "temporal", "graph", "document")

    def __init__(self, d_model: int = 64, n_heads: int = 4, dropout: float = 0.15) -> None:
        super().__init__()
        self.d_model = d_model
        self.mod_embeddings = nn.Embedding(len(self.MODALITY_ORDER), d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.gate = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, modality_embeddings: dict[str, torch.Tensor]) -> torch.Tensor:
        if not modality_embeddings:
            raise ValueError("At least one financial modality must be provided to AFFM.")

        tokens: list[torch.Tensor] = []
        device = next(iter(modality_embeddings.values())).device
        for idx, name in enumerate(self.MODALITY_ORDER):
            if name in modality_embeddings:
                mod_id = torch.tensor([idx], device=device, dtype=torch.long)
                tok = modality_embeddings[name] + self.mod_embeddings(mod_id)
                tokens.append(tok.unsqueeze(1))

        # seq: (B, M_present, d_model)
        seq = torch.cat(tokens, dim=1)
        if seq.size(1) > 1:
            attn_out, _ = self.attn(seq, seq, seq)
            seq = self.norm1(seq + attn_out)
        else:
            seq = self.norm1(seq)

        # Learned attention-gated pooling across present modalities
        weights = torch.softmax(self.gate(seq), dim=1)  # (B, M, 1)
        fused = torch.sum(weights * seq, dim=1)
        return self.out_norm(fused)


class ASTRAEAFinancialFoundationModel(nn.Module):
    """AFFM Research Prototype v1: Shared Multimodal Financial Representation + Probabilistic Heads."""

    def __init__(
        self,
        tab_dim: int,
        seq_dim: int | None = None,
        graph_dim: int | None = None,
        doc_dim: int | None = None,
        d_model: int = 64,
        n_heads: int = 4,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.tab_dim = tab_dim
        self.seq_dim = seq_dim
        self.graph_dim = graph_dim
        self.doc_dim = doc_dim
        self.d_model = d_model

        # Modality encoders (instantiated cleanly based on available input modalities)
        self.tab_encoder = TabularFinancialEncoder(tab_dim, d_model=d_model, dropout=dropout)
        self.seq_encoder = (
            TemporalSequenceEncoder(seq_dim, d_model=d_model, n_heads=n_heads, dropout=dropout)
            if seq_dim is not None
            else None
        )
        self.graph_encoder = (
            HeterogeneousGraphEncoder(graph_dim, d_model=d_model, dropout=dropout)
            if graph_dim is not None
            else None
        )
        self.doc_encoder = (
            FinancialDocumentEncoder(doc_dim, d_model=d_model, dropout=dropout)
            if doc_dim is not None
            else None
        )

        # Cross-modal alignment & fusion
        self.fusion = CrossModalAlignmentFusion(d_model=d_model, n_heads=n_heads, dropout=dropout)

        # Probabilistic representation bottleneck: z ~ N(mu, diag(sigma^2))
        self.z_mu_head = nn.Linear(d_model, d_model)
        self.z_logvar_head = nn.Linear(d_model, d_model)

        # Contrastive SSL projection head
        self.ssl_projector = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        # Masked tabular reconstruction decoder for SSL & anomaly scoring
        self.tab_decoder = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, tab_dim),
        )

        # Independent task-specific prediction heads (never forcing tasks into a single score!)
        self.task_heads = nn.ModuleDict(
            {
                "fraud": nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1)),
                "credit_default": nn.Sequential(
                    nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1)
                ),
                "risk_forecast": nn.Sequential(
                    nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1)
                ),
                "entity_embedding": nn.Linear(d_model, d_model // 2),
            }
        )

    def encode_modalities(
        self,
        x_tab: torch.Tensor | None = None,
        x_seq: torch.Tensor | None = None,
        x_graph: torch.Tensor | None = None,
        edge_index: torch.Tensor | None = None,
        x_doc: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        embs: dict[str, torch.Tensor] = {}
        if x_tab is not None:
            embs["tabular"] = self.tab_encoder(x_tab)
        if x_seq is not None and self.seq_encoder is not None:
            embs["temporal"] = self.seq_encoder(x_seq)
        if x_graph is not None and self.graph_encoder is not None:
            ei = (
                edge_index
                if edge_index is not None
                else torch.zeros((2, 0), dtype=torch.long, device=x_graph.device)
            )
            embs["graph"] = self.graph_encoder(x_graph, ei)
        if x_doc is not None and self.doc_encoder is not None:
            embs["document"] = self.doc_encoder(x_doc)
        return embs

    def forward(
        self,
        x_tab: torch.Tensor | None = None,
        x_seq: torch.Tensor | None = None,
        x_graph: torch.Tensor | None = None,
        edge_index: torch.Tensor | None = None,
        x_doc: torch.Tensor | None = None,
        active_tasks: tuple[str, ...] = ("fraud", "credit_default", "risk_forecast"),
        decode_tabular: bool = False,
    ) -> AFFMOutput:
        mod_embs = self.encode_modalities(
            x_tab=x_tab, x_seq=x_seq, x_graph=x_graph, edge_index=edge_index, x_doc=x_doc
        )
        fused = self.fusion(mod_embs)
        z_mu = self.z_mu_head(fused)
        z_logvar = torch.clamp(self.z_logvar_head(fused), -6.0, 2.0)
        z_std = torch.exp(0.5 * z_logvar)
        z_sample = z_mu + z_std * torch.randn_like(z_std) if self.training else z_mu

        task_logits: dict[str, torch.Tensor] = {}
        for t_name in active_tasks:
            if t_name in self.task_heads:
                out = self.task_heads[t_name](z_sample)
                task_logits[t_name] = out.squeeze(-1) if out.size(-1) == 1 else out

        recon = self.tab_decoder(z_sample) if decode_tabular else None
        latent_unc = z_std.mean(dim=1)
        return AFFMOutput(
            z_mu=z_mu,
            z_logvar=z_logvar,
            z_sample=z_sample,
            latent_uncertainty=latent_unc,
            modality_embeddings=mod_embs,
            task_logits=task_logits,
            reconstructed_tabular=recon,
        )

    def cross_modal_alignment_loss(
        self,
        mod_embs: dict[str, torch.Tensor],
        temperature: float = 0.15,
    ) -> torch.Tensor:
        """CLIP-style symmetric InfoNCE loss aligning different modalities of the same entity."""
        names = list(mod_embs.keys())
        if len(names) < 2:
            return torch.tensor(0.0, device=next(iter(mod_embs.values())).device)

        z_a = F.normalize(self.ssl_projector(mod_embs[names[0]]), dim=-1)
        z_b = F.normalize(self.ssl_projector(mod_embs[names[1]]), dim=-1)
        logits = (z_a @ z_b.T) / temperature
        targets = torch.arange(z_a.size(0), device=z_a.device)
        return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))
