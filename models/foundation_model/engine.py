"""Engine 11 — ASTRAEA Financial Foundation Model (AFFM) High-Level Engine Interface."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from astraea.interfaces import (
    DecisionRecommendation,
    EngineAssessment,
    RiskScale,
    UncertaintyEstimate,
)
from models.foundation_model.affm import ASTRAEAFinancialFoundationModel
from models.foundation_model.trainer import AFFMTrainer, SSLPretrainStats


class ASTRAEAFoundationModelEngine:
    """Engine 11: Multimodal financial representation learning, SSL pretraining, and transfer heads."""

    engine_id: str = "engine_11_affm"
    scale: RiskScale = RiskScale.MESO

    def __init__(
        self,
        tab_dim: int,
        seq_dim: int | None = None,
        graph_dim: int | None = None,
        doc_dim: int | None = None,
        d_model: int = 64,
        seed: int = 42,
    ) -> None:
        self.seed = seed
        self.d_model = d_model
        self._tab_scaler = StandardScaler()
        self._seq_scaler = StandardScaler() if seq_dim is not None else None
        self._fitted_scalers = False

        self.model = ASTRAEAFinancialFoundationModel(
            tab_dim=tab_dim,
            seq_dim=seq_dim,
            graph_dim=graph_dim,
            doc_dim=doc_dim,
            d_model=d_model,
        )
        self.trainer = AFFMTrainer(self.model, seed=seed)
        self._latent_unc_threshold: float = 0.75

    def _scale_inputs(
        self,
        X_tab: np.ndarray,
        X_seq: np.ndarray | None = None,
        fit: bool = False,
        fit_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        if fit:
            ref = X_tab[fit_mask] if fit_mask is not None and np.any(fit_mask) else X_tab
            self._tab_scaler.fit(ref)
            if X_seq is not None and self._seq_scaler is not None:
                ref_s = X_seq[fit_mask] if fit_mask is not None and np.any(fit_mask) else X_seq
                self._seq_scaler.fit(ref_s.reshape(-1, ref_s.shape[-1]))
            self._fitted_scalers = True

        xt = np.clip(self._tab_scaler.transform(X_tab), -8.0, 8.0).astype(np.float32)
        xs = None
        if X_seq is not None and self._seq_scaler is not None:
            n, l_len, d = X_seq.shape
            xs = np.clip(self._seq_scaler.transform(X_seq.reshape(-1, d)), -8.0, 8.0).reshape(n, l_len, d).astype(np.float32)
        return xt, xs

    def pretrain(
        self,
        X_tab: np.ndarray,
        X_seq: np.ndarray | None = None,
        X_doc: np.ndarray | None = None,
        epochs: int = 18,
    ) -> SSLPretrainStats:
        xt, xs = self._scale_inputs(X_tab, X_seq, fit=True)
        stats = self.trainer.pretrain_ssl(xt, xs, X_doc, epochs=epochs)
        # Calibrate baseline latent uncertainty threshold on pretraining data
        _, unc = self.encode(X_tab, X_seq, X_doc)
        self._latent_unc_threshold = float(np.quantile(unc, 0.95))
        return stats

    def finetune(
        self,
        X_tab: np.ndarray,
        task_targets: dict[str, tuple[np.ndarray, str]],
        X_seq: np.ndarray | None = None,
        X_doc: np.ndarray | None = None,
        epochs: int = 20,
        use_pcgrad: bool = True,
    ) -> dict[str, float]:
        xt, xs = self._scale_inputs(X_tab, X_seq, fit=(not self._fitted_scalers))
        return self.trainer.finetune_multitask(
            xt, task_targets, X_seq=xs, X_doc=X_doc, epochs=epochs, use_pcgrad=use_pcgrad
        )

    def encode(
        self,
        X_tab: np.ndarray,
        X_seq: np.ndarray | None = None,
        X_doc: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (z_mu [N, d_model], latent_uncertainty [N]) for downstream tasks."""
        xt, xs = self._scale_inputs(X_tab, X_seq, fit=False)
        self.model.eval()
        with torch.no_grad():
            out = self.model(
                x_tab=torch.from_numpy(xt).to(self.trainer.device),
                x_seq=torch.from_numpy(xs).to(self.trainer.device) if xs is not None else None,
                x_doc=torch.from_numpy(X_doc.astype(np.float32)).to(self.trainer.device)
                if X_doc is not None
                else None,
                active_tasks=(),
            )
            return (
                out.z_mu.detach().cpu().numpy().astype(np.float64),
                out.latent_uncertainty.detach().cpu().numpy().astype(np.float64),
            )

    def predict_task(
        self,
        task_name: str,
        X_tab: np.ndarray,
        X_seq: np.ndarray | None = None,
        X_doc: np.ndarray | None = None,
        kind: str = "binary",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (predictions, latent_uncertainty) for a named task head."""
        xt, xs = self._scale_inputs(X_tab, X_seq, fit=False)
        self.model.eval()
        with torch.no_grad():
            out = self.model(
                x_tab=torch.from_numpy(xt).to(self.trainer.device),
                x_seq=torch.from_numpy(xs).to(self.trainer.device) if xs is not None else None,
                x_doc=torch.from_numpy(X_doc.astype(np.float32)).to(self.trainer.device)
                if X_doc is not None
                else None,
                active_tasks=(task_name,),
            )
            raw = out.task_logits[task_name]
            preds = torch.sigmoid(raw) if kind == "binary" else raw
            return (
                preds.detach().cpu().numpy().astype(np.float64),
                out.latent_uncertainty.detach().cpu().numpy().astype(np.float64),
            )

    def predict_graph_task(
        self,
        X_graph: np.ndarray,
        edge_index: np.ndarray,
        task_name: str = "fraud",
    ) -> tuple[np.ndarray, np.ndarray]:
        xt, _ = self._scale_inputs(X_graph, fit=False)
        self.model.eval()
        with torch.no_grad():
            tx = torch.from_numpy(xt).to(self.trainer.device)
            ei = torch.from_numpy(edge_index.astype(np.int64)).to(self.trainer.device)
            out = self.model(x_tab=tx, x_graph=tx, edge_index=ei, active_tasks=(task_name,))
            probs = torch.sigmoid(out.task_logits[task_name]).detach().cpu().numpy().astype(np.float64)
            unc = out.latent_uncertainty.detach().cpu().numpy().astype(np.float64)
            return probs, unc

    def assess(
        self,
        entity_id: str,
        as_of: datetime,
        context: dict[str, Any],
    ) -> EngineAssessment:
        task_name = str(context.get("task_name", "credit_default"))
        x_tab = np.asarray(context["x_tab"], dtype=np.float64).reshape(1, -1)
        x_seq = (
            np.asarray(context["x_seq"], dtype=np.float64).reshape(1, *np.asarray(context["x_seq"]).shape[-2:])
            if "x_seq" in context and context["x_seq"] is not None
            else None
        )
        x_doc = (
            np.asarray(context["x_doc"], dtype=np.float64).reshape(1, -1)
            if "x_doc" in context and context["x_doc"] is not None
            else None
        )
        preds, unc = self.predict_task(task_name, x_tab, x_seq, x_doc, kind="binary")
        p = float(preds[0])
        ep = float(unc[0])
        al = float(np.sqrt(max(0.0, p * (1.0 - p))))
        shift_flag = bool(ep > self._latent_unc_threshold)
        rec = (
            DecisionRecommendation.FLAG_DISTRIBUTION_SHIFT
            if shift_flag
            else (
                DecisionRecommendation.PRIORITIZE_INVESTIGATION
                if p >= 0.5
                else DecisionRecommendation.MONITOR
            )
        )
        return EngineAssessment(
            engine_id=self.engine_id,
            scale=self.scale,
            entity_id=entity_id,
            as_of=as_of,
            point_estimate=p,
            metric_name=f"affm_{task_name}_probability",
            uncertainty=UncertaintyEstimate(
                epistemic=round(ep, 5),
                aleatoric=round(al, 5),
                total=round(float(np.sqrt(ep**2 + al**2)), 5),
                distribution_shift_flag=shift_flag,
                abstained=shift_flag,
                abstention_reason="Elevated AFFM latent uncertainty (potential distribution shift)"
                if shift_flag
                else None,
            ),
            recommendation=rec,
            evidence={
                "task_name": task_name,
                "latent_dim": self.d_model,
                "latent_uncertainty_threshold": round(self._latent_unc_threshold, 5),
                "modalities_active": [
                    m
                    for m, v in (("tabular", x_tab), ("temporal", x_seq), ("document", x_doc))
                    if v is not None
                ],
            },
            assumptions=[
                "Shared AFFM representations use task-specific heads to minimize negative transfer",
                "Self-supervised pretraining uses strictly non-test / pre-cutoff records",
            ],
            requires_human_review=True,
        )
