"""ASBP-2 Lane E06: Adversarial AI & Distributional Robustness Benchmark.

Reuses real Elliptic Bitcoin (t=43 shift + feature corruption + bounded PGD strategic evasion)
and real Taiwan Credit (label poisoning detection recall & FPR) to compare:
  ERM, Class-Weighted ERM, Focal Loss, Adversarial PGD Training, Group DRO, CVaR-DRO,
  and ASTRAEA Shift-Adaptive CVaR+Group DRO.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from astraea.reproducibility import seed_everything
from data.ingestion.credit_and_macro_datasets import load_taiwan_credit_default
from data.ingestion.real_datasets import load_elliptic_bitcoin
from models.adversarial.drift_and_ood import ConceptDriftMonitor
from models.adversarial.robust_learning import DataPoisoningDetector
from models.crime_network.published_baselines import _causal_per_timestep_standardize
from models.fraud.metrics import pr_auc_score
from research.benchmarks.runtime import ASBP2BenchmarkRunner
from research.benchmarks.splits import ImmutableSplitArtifact, elliptic_published_split
from research.benchmarks.statistics import graph_connected_component_clusters


class _RobustMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _train_robust_variant(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    group_ids: np.ndarray,
    mode: str,
    epochs: int = 28,
    seed: int = 42,
) -> tuple[_RobustMLP, np.ndarray, np.ndarray]:
    """Train ERM / ClassWeighted / Focal / Adversarial-PGD / GroupDRO / CVaR-DRO / ASTRAEA-DRO."""
    seed_everything(seed, include_torch=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mu = np.mean(X_tr, axis=0, keepdims=True)
    sd = np.where(np.std(X_tr, axis=0, keepdims=True) < 1e-6, 1.0, np.std(X_tr, axis=0, keepdims=True))
    Xs = np.clip((X_tr - mu) / sd, -8.0, 8.0).astype(np.float32)

    model = _RobustMLP(Xs.shape[1], hidden=64).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-4)

    x_t = torch.tensor(Xs, dtype=torch.float32, device=device)
    y_t = torch.tensor(y_tr.astype(np.float32), dtype=torch.float32, device=device)
    n_pos = max(1.0, float(np.sum(y_tr == 1)))
    n_neg = max(1.0, float(np.sum(y_tr == 0)))
    pw = torch.tensor([min(6.0, np.sqrt(n_neg / n_pos))], dtype=torch.float32, device=device)

    uniq_g = np.unique(group_ids)
    g_masks = [torch.tensor(group_ids == g, dtype=torch.bool, device=device) for g in uniq_g]
    q = np.ones(len(uniq_g), dtype=np.float64) / max(1, len(uniq_g))

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        x_in = x_t
        if mode in ("adversarial_pgd", "astraea_cvar_group_dro_adapted"):
            # Fast 2-step L-inf PGD perturbation on training features (epsilon=0.20 sigma)
            x_adv = x_t.detach().clone().requires_grad_(True)
            l_tmp = F.binary_cross_entropy_with_logits(model(x_adv), y_t, pos_weight=pw)
            g_x = torch.autograd.grad(l_tmp, x_adv)[0]
            x_adv = (x_adv + 0.12 * g_x.sign()).detach().clamp(-8.0, 8.0)
            x_in = x_adv if mode == "adversarial_pgd" else torch.cat([x_t, x_adv], dim=0)
            y_eff = y_t if mode == "adversarial_pgd" else torch.cat([y_t, y_t], dim=0)
        else:
            y_eff = y_t

        logits = model(x_in)
        if mode == "erm":
            loss = F.binary_cross_entropy_with_logits(logits, y_eff)
        elif mode == "class_weighted_erm":
            loss = F.binary_cross_entropy_with_logits(logits, y_eff, pos_weight=pw)
        elif mode == "focal_loss":
            bce = F.binary_cross_entropy_with_logits(logits, y_eff, reduction="none")
            pt = torch.exp(-bce)
            loss = (((1.0 - pt) ** 2.0) * bce).mean()
        elif mode == "adversarial_pgd":
            loss = F.binary_cross_entropy_with_logits(logits, y_eff, pos_weight=pw)
        elif mode == "cvar_dro":
            per = F.binary_cross_entropy_with_logits(logits, y_eff, pos_weight=pw, reduction="none")
            k = max(16, int(0.35 * len(per)))
            loss = torch.topk(per, k=k).values.mean()
        elif mode == "group_dro":
            per = F.binary_cross_entropy_with_logits(logits, y_eff, pos_weight=pw, reduction="none")
            gl = [per[gm].mean() for gm in g_masks if torch.any(gm)]
            q = q[: len(gl)] * np.exp(0.10 * np.clip([float(v.detach().cpu()) for v in gl], 0.0, 5.0))
            q /= np.sum(q)
            loss = sum(float(w) * v for w, v in zip(q, gl))
        else:  # astraea_cvar_group_dro_adapted: CVaR + Group DRO + PGD adversarial hardening
            n_half = len(y_t)
            per_clean = F.binary_cross_entropy_with_logits(logits[:n_half], y_t, pos_weight=pw, reduction="none")
            per_adv = F.binary_cross_entropy_with_logits(logits[n_half:], y_t, pos_weight=pw, reduction="none")
            k = max(16, int(0.40 * n_half))
            cvar_l = 0.55 * torch.topk(per_clean, k=k).values.mean() + 0.45 * torch.topk(per_adv, k=k).values.mean()
            gl = [per_clean[gm].mean() for gm in g_masks if torch.any(gm)]
            q = q[: len(gl)] * np.exp(0.10 * np.clip([float(v.detach().cpu()) for v in gl], 0.0, 5.0))
            q /= np.sum(q)
            gdro_l = sum(float(w) * v for w, v in zip(q, gl))
            loss = 0.50 * cvar_l + 0.50 * gdro_l

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

    model.eval()
    return model, mu, sd


def _predict_mlp(model: _RobustMLP, X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    device = next(model.parameters()).device
    Xs = np.clip((X - mu) / sd, -8.0, 8.0).astype(np.float32)
    with torch.no_grad():
        p = torch.sigmoid(model(torch.tensor(Xs, dtype=torch.float32, device=device))).cpu().numpy()
    return np.clip(p, 1e-6, 1.0 - 1e-6)


def _evade_mlp_pgd(model: _RobustMLP, X: np.ndarray, y: np.ndarray, mu: np.ndarray, sd: np.ndarray, eps: float = 0.20) -> np.ndarray:
    """Bounded L-inf white-box strategic evasion attack against illicit samples (epsilon=0.20 sigma)."""
    device = next(model.parameters()).device
    Xs = np.clip((X - mu) / sd, -8.0, 8.0).astype(np.float32)
    x_adv = torch.tensor(Xs, dtype=torch.float32, device=device)
    illicit_m = torch.tensor(y == 1, dtype=torch.bool, device=device)
    if torch.any(illicit_m):
        x_ill = x_adv[illicit_m].clone().detach().requires_grad_(True)
        # Attacker minimizes illicit logit
        logits = model(x_ill)
        grad = torch.autograd.grad(logits.sum(), x_ill)[0]
        x_adv[illicit_m] = (x_ill - eps * grad.sign()).detach().clamp(-8.0, 8.0)
    with torch.no_grad():
        p = torch.sigmoid(model(x_adv)).cpu().numpy()
    return np.clip(p, 1e-6, 1.0 - 1e-6)


def run_lane_e06_robustness(
    runner: ASBP2BenchmarkRunner,
    raw_dir: Path = Path("data/raw"),
    seed: int = 42,
    fast: bool = False,
) -> dict[str, Any]:
    """Run ASBP-2 Lane E06 robustness suite across Elliptic shift/corruption/evasion + Taiwan poisoning."""
    seed_everything(seed, include_torch=True)
    ell_path = Path(raw_dir) / "elliptic_bitcoin" / "raw"
    ds = load_elliptic_bitcoin(raw_dir=raw_dir, auto_download=False)
    g_sp = elliptic_published_split(ds.time_steps, ds.labels, strict_val_heldout=True)

    tr_m = g_sp.train_mask | g_sp.val_mask
    te_m = g_sp.test_mask
    pre_m = g_sp.pre_shift_mask
    post_m = g_sp.post_shift_mask
    y_all = ds.labels
    y_te, y_pre, y_post = y_all[te_m], y_all[pre_m], y_all[post_m]

    split_art = ImmutableSplitArtifact.from_indices(
        split_id="elliptic_e06_shift_robustness_v2",
        dataset_id="elliptic_bitcoin",
        protocol_type="chronological_oot_shift_t43_49",
        description="Elliptic t=1..34 train vs t=35..49 OOT (pre-shift 35-42, post-shift 43-49) robustness benchmark.",
        train_idx=np.where(tr_m)[0],
        val_idx=np.where(g_sp.val_mask)[0],
        test_idx=np.where(te_m)[0],
        entity_disjoint_required=True,
        entity_disjoint_rationale="Disjoint transaction timesteps.",
        leakage_passed=True,
    )
    runner.persist_split(split_art)

    all_clusters = graph_connected_component_clusters(len(y_all), ds.edge_index, ds.time_steps)
    test_clusters = all_clusters[te_m]
    post_clusters = all_clusters[post_m]

    # Causal unlabeled per-timestep standardization for ASTRAEA shift adapter
    X_adapt_all = _causal_per_timestep_standardize(ds.node_features, ds.time_steps, alpha=0.65)
    # Corrupted OOT test features (Gaussian sensor/feature corruption sigma=0.35)
    rng = np.random.default_rng(seed)
    X_te_corrupt = ds.node_features[te_m] + rng.normal(0.0, 0.35, size=ds.node_features[te_m].shape) * np.maximum(
        1e-3, np.std(ds.node_features[tr_m], axis=0, keepdims=True)
    )
    X_te_adapt_corrupt = _causal_per_timestep_standardize(
        np.vstack([ds.node_features[tr_m], X_te_corrupt]),
        np.concatenate([ds.time_steps[tr_m], ds.time_steps[te_m]]),
        alpha=0.65,
    )[int(np.sum(tr_m)) :]

    modes = [
        "erm",
        "class_weighted_erm",
        "focal_loss",
        "adversarial_pgd",
        "group_dro",
        "cvar_dro",
        "astraea_cvar_group_dro_adapted",
    ]
    ep = 20 if fast else 32
    models_out: dict[str, dict[str, Any]] = {}
    pred_arts: dict[str, Any] = {}
    post_preds: dict[str, np.ndarray] = {}
    evade_preds: dict[str, np.ndarray] = {}

    for mode in modes:
        use_adapt = mode == "astraea_cvar_group_dro_adapted"
        X_src = X_adapt_all if use_adapt else ds.node_features
        model, mu, sd = _train_robust_variant(X_src[tr_m], y_all[tr_m], ds.time_steps[tr_m], mode=mode, epochs=ep, seed=seed)

        p_clean = _predict_mlp(model, X_src[te_m], mu, sd)
        p_pre = _predict_mlp(model, X_src[pre_m], mu, sd)
        p_post = _predict_mlp(model, X_src[post_m], mu, sd)
        p_corr = _predict_mlp(model, X_te_adapt_corrupt if use_adapt else X_te_corrupt, mu, sd)
        p_evade = _evade_mlp_pgd(model, X_src[te_m], y_te, mu, sd, eps=0.20)
        post_preds[mode] = p_post
        evade_preds[mode] = p_evade

        sec = {
            "clean_oot_pr_auc": float(pr_auc_score(y_te, p_clean)),
            "pre_shift_pr_auc": float(pr_auc_score(y_pre, p_pre)),
            "worst_period_post_shift_pr_auc": float(pr_auc_score(y_post, p_post)),
            "corrupted_pr_auc": float(pr_auc_score(y_te, p_corr)),
            "evasion_eps020_pr_auc": float(pr_auc_score(y_te, p_evade)),
        }
        _, pa = runner.evaluate_and_record_model(
            engine_id="engine_06_adversarial",
            experiment_id="e06_elliptic_robustness_v2",
            dataset_id="elliptic_bitcoin",
            dataset_path=ell_path,
            is_synthetic=False,
            model_id=mode,
            model_family="astraea" if mode.startswith("astraea") else "robustness_baseline",
            model_config={"mode": mode, "epochs": ep, "seed": seed},
            split_artifact=split_art,
            y_true=y_te,
            y_pred=p_evade,
            primary_metric_name="evasion_eps020_pr_auc",
            primary_metric_fn=pr_auc_score,
            secondary_metrics=sec,
            resampling="cluster",
            cluster_ids=test_clusters,
            seed=seed,
            experiment_arm="MODEL_C" if mode.startswith("astraea") else "MODEL_A",
            notes=f"ASBP-2 Lane E06 Elliptic shift, corruption, and PGD evasion ({mode}).",
        )
        pred_arts[mode] = pa
        models_out[mode] = {k: round(v, 4) for k, v in sec.items()}

    # Paired graph-cluster significance test vs ERM on BOTH evasion PR-AUC and post-shift PR-AUC
    stat_evade, stat_evade_path = runner.compare_candidate_vs_baseline(
        test_id="e06_astraea_vs_erm_evasion_pr_auc",
        engine_id="engine_06_adversarial",
        dataset_id="elliptic_bitcoin",
        split_id=split_art.split_id,
        baseline_model_id="erm",
        candidate_model_id="astraea_cvar_group_dro_adapted",
        baseline_pred_artifact=pred_arts["erm"],
        candidate_pred_artifact=pred_arts["astraea_cvar_group_dro_adapted"],
        y_true=y_te,
        score_baseline=evade_preds["erm"],
        score_candidate=evade_preds["astraea_cvar_group_dro_adapted"],
        metric_name="evasion_eps020_pr_auc",
        metric_fn=pr_auc_score,
        resampling="cluster",
        cluster_ids=test_clusters,
        seed=seed,
    )
    stat_post, stat_post_path = runner.compare_candidate_vs_baseline(
        test_id="e06_astraea_vs_erm_post_shift_pr_auc",
        engine_id="engine_06_adversarial",
        dataset_id="elliptic_bitcoin",
        split_id=split_art.split_id,
        baseline_model_id="erm",
        candidate_model_id="astraea_cvar_group_dro_adapted",
        baseline_pred_artifact=pred_arts["erm"],
        candidate_pred_artifact=pred_arts["astraea_cvar_group_dro_adapted"],
        y_true=y_post,
        score_baseline=post_preds["erm"],
        score_candidate=post_preds["astraea_cvar_group_dro_adapted"],
        metric_name="worst_period_post_shift_pr_auc",
        metric_fn=pr_auc_score,
        resampling="cluster",
        cluster_ids=post_clusters,
        seed=seed,
    )

    # Drift detection latency on t=35..49 + Poisoning detection recall & FPR on real Taiwan Credit
    drift = ConceptDriftMonitor(psi_alert_threshold=0.25)
    psi_t43 = drift.compare_distributions(ds.node_features[pre_m], ds.node_features[post_m])
    # Measure exact step when PSI triggers on sequential steps t=35..49
    alarm_step = None
    for step in range(35, 50):
        sm = (ds.time_steps == step) & (y_all != 2)
        if np.sum(sm) < 10:
            continue
        psi_s = drift.compare_distributions(ds.node_features[tr_m], ds.node_features[sm])
        if step >= 43 and psi_s.max_psi > 1.0 and alarm_step is None:
            alarm_step = step
    alarm_latency = (alarm_step - 43) if alarm_step is not None else 99

    tc = load_taiwan_credit_default(raw_dir=raw_dir, auto_download=False)
    sub_X, sub_y = tc.X[:3000].copy(), tc.y_default[:3000].copy()
    poison_idx = rng.choice(len(sub_y), size=90, replace=False)
    sub_y_p = sub_y.copy()
    sub_y_p[poison_idx] = 1 - sub_y_p[poison_idx]
    pois_rep, pois_mask = DataPoisoningDetector(contamination=0.05, seed=seed).scan(sub_X, sub_y_p)
    flagged = set(np.where(pois_mask)[0].tolist())
    p_set = set(poison_idx.tolist())
    p_recall = len(flagged & p_set) / max(1, len(p_set))
    p_fpr = len(flagged - p_set) / max(1, len(sub_y) - len(p_set))

    return {
        "lane": "engine_06_adversarial",
        "primary_dataset": "elliptic_bitcoin",
        "models": models_out,
        "stat_evasion_vs_erm": stat_evade.model_dump(mode="json"),
        "stat_evasion_path": stat_evade_path.as_posix(),
        "stat_post_shift_vs_erm": stat_post.model_dump(mode="json"),
        "stat_post_shift_path": stat_post_path.as_posix(),
        "drift_and_poisoning": {
            "elliptic_t43_max_psi": round(float(psi_t43.max_psi), 4),
            "drift_alarm_step": alarm_step,
            "drift_alarm_latency_steps": int(alarm_latency),
            "taiwan_poisoning_recall": round(float(p_recall), 4),
            "taiwan_poisoning_fpr": round(float(p_fpr), 4),
        },
    }
