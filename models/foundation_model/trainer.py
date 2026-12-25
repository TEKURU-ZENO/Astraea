"""AFFM Stage 1 Self-Supervised Pretraining & Stage 2 PCGrad Multi-Task Trainer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.foundation_model.affm import ASTRAEAFinancialFoundationModel


@dataclass
class SSLPretrainStats:
    epochs: int
    initial_loss: float
    final_loss: float
    final_recon_loss: float
    final_contrastive_loss: float


def _project_conflicting_gradients(
    shared_params: list[nn.Parameter],
    task_losses: list[torch.Tensor],
) -> None:
    """PCGrad (Yu et al., NeurIPS 2020): projects conflicting task gradients onto normal plane
    to actively reduce negative transfer across heterogeneous financial tasks.
    """
    if len(task_losses) == 1:
        task_losses[0].backward()
        return

    grads_per_task: list[list[torch.Tensor]] = []
    for idx, loss in enumerate(task_losses):
        retain = idx < len(task_losses) - 1
        g_list = torch.autograd.grad(
            loss, shared_params, retain_graph=retain, allow_unused=True
        )
        grads_per_task.append(
            [g.clone() if g is not None else torch.zeros_like(p) for g, p in zip(g_list, shared_params)]
        )

    # Flatten each task's shared-backbone gradient for exact pairwise conflict projection
    flat_grads = [torch.cat([g.reshape(-1) for g in gl]) for gl in grads_per_task]
    projected = [fg.clone() for fg in flat_grads]

    n_tasks = len(flat_grads)
    for i in range(n_tasks):
        for j in range(n_tasks):
            if i == j:
                continue
            dot = torch.dot(projected[i], flat_grads[j])
            if dot < 0.0:
                denom = torch.dot(flat_grads[j], flat_grads[j]) + 1e-12
                projected[i] = projected[i] - (dot / denom) * flat_grads[j]

    merged_flat = torch.stack(projected, dim=0).mean(dim=0)
    offset = 0
    for p in shared_params:
        numel = p.numel()
        p.grad = merged_flat[offset : offset + numel].view_as(p).clone()
        offset += numel


class AFFMTrainer:
    """Two-stage trainer: Stage 1 SSL Pretraining + Stage 2 Multi-Task Fine-Tuning with PCGrad."""

    def __init__(
        self,
        model: ASTRAEAFinancialFoundationModel,
        lr_ssl: float = 3e-3,
        lr_finetune: float = 2e-3,
        seed: int = 42,
    ) -> None:
        self.model = model
        self.lr_ssl = lr_ssl
        self.lr_finetune = lr_finetune
        self.seed = seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def pretrain_ssl(
        self,
        X_tab: np.ndarray,
        X_seq: np.ndarray | None = None,
        X_doc: np.ndarray | None = None,
        epochs: int = 18,
        batch_size: int = 256,
        mask_ratio: float = 0.25,
    ) -> SSLPretrainStats:
        """Self-supervised pretraining: masked tabular reconstruction + cross-modal contrastive + KL."""
        torch.manual_seed(self.seed)
        tx_tab = torch.from_numpy(X_tab.astype(np.float32)).to(self.device)
        tx_seq = torch.from_numpy(X_seq.astype(np.float32)).to(self.device) if X_seq is not None else None
        tx_doc = torch.from_numpy(X_doc.astype(np.float32)).to(self.device) if X_doc is not None else None

        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr_ssl, weight_decay=1e-3)
        n = len(tx_tab)
        eff_bs = min(batch_size, max(32, n))

        init_loss = 0.0
        final_loss = 0.0
        final_recon = 0.0
        final_con = 0.0

        self.model.train()
        for ep in range(epochs):
            perm = torch.randperm(n, device=self.device)
            ep_loss = 0.0
            ep_recon = 0.0
            ep_con = 0.0
            batches = 0

            for start in range(0, n, eff_bs):
                idx = perm[start : start + eff_bs]
                if len(idx) < 4:
                    continue
                btab = tx_tab[idx]
                bseq = tx_seq[idx] if tx_seq is not None else None
                bdoc = tx_doc[idx] if tx_doc is not None else None

                # View 1: masked tabular + noisy sequence
                mask = (torch.rand_like(btab) < mask_ratio).float()
                btab_masked = btab * (1.0 - mask)
                out1 = self.model(
                    x_tab=btab_masked, x_seq=bseq, x_doc=bdoc, active_tasks=(), decode_tabular=True
                )

                # Masked MSE reconstruction loss (focus on masked positions + small global term)
                assert out1.reconstructed_tabular is not None
                sq_err = (out1.reconstructed_tabular - btab) ** 2
                recon_loss = (
                    (sq_err * mask).sum() / torch.clamp(mask.sum(), min=1.0)
                    + 0.25 * sq_err.mean()
                )

                # Cross-modal contrastive alignment (if >=2 modalities) or SimCLR self-view alignment
                if len(out1.modality_embeddings) >= 2:
                    con_loss = self.model.cross_modal_alignment_loss(out1.modality_embeddings)
                else:
                    mask2 = (torch.rand_like(btab) < mask_ratio).float()
                    out2 = self.model(
                        x_tab=btab * (1.0 - mask2), active_tasks=(), decode_tabular=False
                    )
                    za = F.normalize(self.model.ssl_projector(out1.z_mu), dim=-1)
                    zb = F.normalize(self.model.ssl_projector(out2.z_mu), dim=-1)
                    logits = (za @ zb.T) / 0.15
                    targets = torch.arange(len(idx), device=self.device)
                    con_loss = 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))

                # Variational KL regularization on probabilistic bottleneck
                kl_loss = -0.5 * torch.mean(
                    1.0 + out1.z_logvar - out1.z_mu.pow(2) - out1.z_logvar.exp()
                )
                loss = recon_loss + 0.30 * con_loss + 0.01 * kl_loss

                opt.zero_grad()
                loss.backward()
                opt.step()

                ep_loss += float(loss.item())
                ep_recon += float(recon_loss.item())
                ep_con += float(con_loss.item())
                batches += 1

            avg_l = ep_loss / max(1, batches)
            if ep == 0:
                init_loss = avg_l
            final_loss = avg_l
            final_recon = ep_recon / max(1, batches)
            final_con = ep_con / max(1, batches)

        return SSLPretrainStats(
            epochs=epochs,
            initial_loss=round(init_loss, 5),
            final_loss=round(final_loss, 5),
            final_recon_loss=round(final_recon, 5),
            final_contrastive_loss=round(final_con, 5),
        )

    def finetune_multitask(
        self,
        X_tab: np.ndarray,
        task_targets: dict[str, tuple[np.ndarray, str]],
        X_seq: np.ndarray | None = None,
        X_doc: np.ndarray | None = None,
        epochs: int = 20,
        batch_size: int = 256,
        use_pcgrad: bool = True,
    ) -> dict[str, float]:
        """Fine-tune AFFM on one or more tasks (`task_name -> (y_array, 'binary'|'regression')`)."""
        torch.manual_seed(self.seed)
        tx_tab = torch.from_numpy(X_tab.astype(np.float32)).to(self.device)
        tx_seq = torch.from_numpy(X_seq.astype(np.float32)).to(self.device) if X_seq is not None else None
        tx_doc = torch.from_numpy(X_doc.astype(np.float32)).to(self.device) if X_doc is not None else None

        y_tensors: dict[str, tuple[torch.Tensor, str, torch.Tensor | None]] = {}
        for t_name, (y_arr, kind) in task_targets.items():
            yt = torch.from_numpy(np.asarray(y_arr, dtype=np.float32)).to(self.device)
            pw = None
            if kind == "binary":
                n_pos = max(1.0, float(torch.sum(yt == 1.0).item()))
                n_neg = max(1.0, float(torch.sum(yt == 0.0).item()))
                # Mild sqrt balancing preserves probability calibration while handling skew
                pw = torch.tensor([min(5.0, float(np.sqrt(n_neg / n_pos)))], device=self.device)
            y_tensors[t_name] = (yt, kind, pw)

        active_tasks = tuple(task_targets.keys())
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr_finetune, weight_decay=1e-3)

        # Partition shared backbone params vs task head params for PCGrad
        head_param_ids = {id(p) for p in self.model.task_heads.parameters()}
        shared_params = [p for p in self.model.parameters() if p.requires_grad and id(p) not in head_param_ids]

        n = len(tx_tab)
        eff_bs = min(batch_size, max(32, n))
        final_losses: dict[str, float] = {t: 0.0 for t in active_tasks}

        self.model.train()
        for _ in range(epochs):
            perm = torch.randperm(n, device=self.device)
            accum = {t: 0.0 for t in active_tasks}
            n_b = 0

            for start in range(0, n, eff_bs):
                idx = perm[start : start + eff_bs]
                if len(idx) < 4:
                    continue
                out = self.model(
                    x_tab=tx_tab[idx],
                    x_seq=tx_seq[idx] if tx_seq is not None else None,
                    x_doc=tx_doc[idx] if tx_doc is not None else None,
                    active_tasks=active_tasks,
                )

                per_task_losses: list[torch.Tensor] = []
                for t_name in active_tasks:
                    yt, kind, pw = y_tensors[t_name]
                    pred = out.task_logits[t_name]
                    if kind == "binary":
                        tl = F.binary_cross_entropy_with_logits(pred, yt[idx], pos_weight=pw)
                    else:
                        tl = F.smooth_l1_loss(pred, yt[idx])
                    kl = -0.5 * torch.mean(1.0 + out.z_logvar - out.z_mu.pow(2) - out.z_logvar.exp())
                    total_tl = tl + 0.005 * kl
                    per_task_losses.append(total_tl)
                    accum[t_name] += float(tl.item())

                opt.zero_grad()
                if use_pcgrad and len(per_task_losses) > 1:
                    # 1. Exact task-head gradients directly from each task loss
                    for t_name, tl in zip(active_tasks, per_task_losses):
                        h_params = [p for p in self.model.task_heads[t_name].parameters() if p.requires_grad]
                        h_grads = torch.autograd.grad(tl, h_params, retain_graph=True)
                        for p, g in zip(h_params, h_grads):
                            p.grad = g.clone()
                    # 2. PCGrad conflict-projected gradients for shared representation backbone
                    _project_conflicting_gradients(shared_params, per_task_losses)
                else:
                    sum(per_task_losses).backward()
                opt.step()
                n_b += 1

            final_losses = {t: round(accum[t] / max(1, n_b), 5) for t in active_tasks}

        return final_losses

    def train_graph_ssl_and_finetune(
        self,
        X_graph: np.ndarray,
        edge_index: np.ndarray,
        labels: np.ndarray,
        train_mask: np.ndarray,
        ssl_epochs: int = 30,
        ft_epochs: int = 65,
    ) -> SSLPretrainStats:
        """Graph-mode SSL pretraining (masked feature reconstruction) + node fine-tuning on full graph."""
        torch.manual_seed(self.seed)
        tx = torch.from_numpy(X_graph.astype(np.float32)).to(self.device)
        ei = torch.from_numpy(edge_index.astype(np.int64)).to(self.device)
        ty = torch.from_numpy(labels.astype(np.float32)).to(self.device)
        tmask = torch.from_numpy(train_mask.astype(bool)).to(self.device)

        # Stage 1: Full-graph masked self-supervised pretraining (uses unlabeled nodes too!)
        opt_ssl = torch.optim.AdamW(self.model.parameters(), lr=self.lr_ssl, weight_decay=1e-3)
        init_l = 0.0
        final_l = 0.0
        self.model.train()
        for ep in range(ssl_epochs):
            mask = (torch.rand_like(tx) < 0.25).float()
            tx_m = tx * (1.0 - mask)
            out = self.model(
                x_tab=tx_m, x_graph=tx_m, edge_index=ei, active_tasks=(), decode_tabular=True
            )
            assert out.reconstructed_tabular is not None
            recon = (((out.reconstructed_tabular - tx) ** 2) * mask).sum() / torch.clamp(mask.sum(), min=1.0)
            kl = -0.5 * torch.mean(1.0 + out.z_logvar - out.z_mu.pow(2) - out.z_logvar.exp())
            loss = recon + 0.01 * kl
            opt_ssl.zero_grad()
            loss.backward()
            opt_ssl.step()
            if ep == 0:
                init_l = float(loss.item())
            final_l = float(loss.item())

        # Stage 2: Supervised fine-tuning on labeled train_mask
        y_tr = ty[tmask]
        n_pos = max(1.0, float(torch.sum(y_tr == 1.0).item()))
        n_neg = max(1.0, float(torch.sum(y_tr == 0.0).item()))
        pw = torch.tensor([min(6.0, float(np.sqrt(n_neg / n_pos)))], device=self.device)
        opt_ft = torch.optim.AdamW(self.model.parameters(), lr=self.lr_finetune, weight_decay=1e-3)
        for _ in range(ft_epochs):
            out = self.model(x_tab=tx, x_graph=tx, edge_index=ei, active_tasks=("fraud",))
            bce = F.binary_cross_entropy_with_logits(
                out.task_logits["fraud"][tmask], ty[tmask], pos_weight=pw
            )
            kl = -0.5 * torch.mean(1.0 + out.z_logvar - out.z_mu.pow(2) - out.z_logvar.exp())
            loss = bce + 0.005 * kl
            opt_ft.zero_grad()
            loss.backward()
            opt_ft.step()

        return SSLPretrainStats(
            epochs=ssl_epochs,
            initial_loss=round(init_l, 5),
            final_loss=round(final_l, 5),
            final_recon_loss=round(final_l, 5),
            final_contrastive_loss=0.0,
        )
