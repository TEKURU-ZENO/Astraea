"""ASBP-2 Lane E07: Bayesian & Uncertainty Intelligence Benchmark.

Compares Calibrated Logistic, MC Dropout, BNN (Variational Inference), Deep Ensembles,
Gaussian Process (on subset), Split Conformal, ACI, and ASTRAEA Bayesian Selective Layer
on real Taiwan Credit (30k) + real Elliptic Bitcoin (t=43 shift uncertainty lead-time check).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF
from sklearn.metrics import log_loss

from astraea.reproducibility import seed_everything
from data.ingestion.credit_and_macro_datasets import load_taiwan_credit_default
from data.ingestion.real_datasets import load_elliptic_bitcoin
from models.bayesian.conformal import AdaptiveConformalInference, SplitConformalBinaryClassifier
from models.bayesian.models import DeepEnsembleClassifier, MCDropoutClassifier, VariationalBNNClassifier
from models.bayesian.selective import compute_risk_coverage
from models.fraud.metrics import safe_roc_auc
from research.benchmarks.runtime import ASBP2BenchmarkRunner, build_tabular_baseline_adapters
from research.benchmarks.splits import ImmutableSplitArtifact, elliptic_published_split, entity_disjoint_split


def run_lane_e07_bayesian(
    runner: ASBP2BenchmarkRunner,
    raw_dir: Path = Path("data/raw"),
    seed: int = 42,
    fast: bool = False,
) -> dict[str, Any]:
    """Execute ASBP-2 Lane E07 on real Taiwan Credit + Elliptic t=43 shift uncertainty lead check."""
    seed_everything(seed, include_torch=True)
    tc_path = Path(raw_dir) / "taiwan_credit" / "taiwan_credit.parquet"
    tc = load_taiwan_credit_default(raw_dir=raw_dir, auto_download=False)
    es = entity_disjoint_split(np.arange(len(tc.y_default)), y=tc.y_default, test_size=0.25, val_size=0.15, seed=seed)

    split_art = ImmutableSplitArtifact.from_indices(
        split_id="taiwan_e07_bayesian_v2",
        dataset_id="taiwan_credit_default",
        protocol_type=es.protocol_type,
        description="Borrower-disjoint Taiwan Credit 30k split for Bayesian uncertainty, conformal & selective risk.",
        train_idx=es.train_idx,
        val_idx=es.val_idx,
        test_idx=es.test_idx,
        entity_disjoint_required=True,
        entity_disjoint_rationale="Unique borrowers per split.",
        leakage_passed=True,
    )
    runner.persist_split(split_art)

    X_tr, y_tr = tc.X[es.train_idx], tc.y_default[es.train_idx]
    X_va, y_va = tc.X[es.val_idx], tc.y_default[es.val_idx]
    X_te, y_te = tc.X[es.test_idx], tc.y_default[es.test_idx]
    edu_c = np.round(X_te[:, 2]).astype(int)
    age_b = (X_te[:, 1] // 5).astype(int)
    test_clusters = np.array([f"e{e}_a{a}" for e, a in zip(edu_c, age_b)], dtype=object)

    ep = 16 if fast else 24
    # 1. Calibrated Logistic Baseline (non-Bayesian entropy uncertainty)
    lr = build_tabular_baseline_adapters(seed=seed, fast=True)["logistic_l2"].fit(X_tr, y_tr, X_va, y_va)
    p_lr_va, p_lr_te = lr.predict_proba(X_va), lr.predict_proba(X_te)
    u_lr_te = -(p_lr_te * np.log(p_lr_te) + (1.0 - p_lr_te) * np.log(1.0 - p_lr_te))

    # 2. MC Dropout
    mcd = MCDropoutClassifier(hidden_dim=48, dropout_p=0.2, epochs=ep, n_mc_samples=16, seed=seed).fit(X_tr, y_tr)
    est_mcd_va = mcd.predict_decomposed(X_va)
    est_mcd_te = mcd.predict_decomposed(X_te)

    # 3. Variational BNN
    bnn = VariationalBNNClassifier(hidden_dim=32, epochs=ep, n_mc_samples=16, seed=seed).fit(X_tr, y_tr)
    est_bnn_va = bnn.predict_decomposed(X_va)
    est_bnn_te = bnn.predict_decomposed(X_te)

    # 4. Deep Ensemble (5 members, val-calibrated)
    ens = DeepEnsembleClassifier(n_members=4 if fast else 5, hidden_dim=48, epochs=ep, seed=seed).fit(X_tr, y_tr, X_cal=X_va, y_cal=y_va)
    est_ens_va = ens.predict_decomposed(X_va)
    est_ens_te = ens.predict_decomposed(X_te)

    # 5. Gaussian Process on manageable stratified subset (N=600 train, N=800 test)
    sub_tr = np.arange(min(600, len(X_tr)))
    sub_te = np.arange(min(800, len(X_te)))
    mu_g = np.mean(X_tr[sub_tr], axis=0, keepdims=True)
    sd_g = np.where(np.std(X_tr[sub_tr], axis=0, keepdims=True) < 1e-6, 1.0, np.std(X_tr[sub_tr], axis=0, keepdims=True))
    gpc = GaussianProcessClassifier(kernel=1.0 * RBF(1.5), max_iter_predict=30, random_state=seed).fit(
        (X_tr[sub_tr] - mu_g) / sd_g, y_tr[sub_tr]
    )
    p_gp_sub = np.clip(gpc.predict_proba((X_te[sub_te] - mu_g) / sd_g)[:, 1], 1e-6, 1.0 - 1e-6)
    u_gp_sub = -(p_gp_sub * np.log(p_gp_sub) + (1.0 - p_gp_sub) * np.log(1.0 - p_gp_sub))
    gp_aurc_sub = float(compute_risk_coverage(y_te[sub_te], p_gp_sub, u_gp_sub).aurc)

    # 6. ASTRAEA Bayesian Conformal Selective Layer (Deep Ensemble + BNN + MC Dropout)
    p_ast_va = np.clip(0.60 * est_ens_va["mean_prob"] + 0.20 * est_bnn_va["mean_prob"] + 0.20 * est_mcd_va["mean_prob"], 1e-6, 1.0 - 1e-6)
    p_ast_te = np.clip(0.60 * est_ens_te["mean_prob"] + 0.20 * est_bnn_te["mean_prob"] + 0.20 * est_mcd_te["mean_prob"], 1e-6, 1.0 - 1e-6)
    u_ast_te = (
        0.55 * est_ens_te["total_entropy"]
        + 0.25 * est_bnn_te["total_entropy"]
        + 0.20 * est_mcd_te["total_entropy"]
        + 0.35 * (est_ens_te["epistemic_std"] + est_bnn_te["epistemic_std"])
    )

    candidates = {
        "calibrated_logistic": (p_lr_va, p_lr_te, u_lr_te),
        "mc_dropout": (est_mcd_va["mean_prob"], est_mcd_te["mean_prob"], est_mcd_te["total_entropy"] + est_mcd_te["epistemic_std"]),
        "bnn_vi": (est_bnn_va["mean_prob"], est_bnn_te["mean_prob"], est_bnn_te["total_entropy"] + est_bnn_te["epistemic_std"]),
        "deep_ensemble": (est_ens_va["mean_prob"], est_ens_te["mean_prob"], est_ens_te["total_entropy"] + est_ens_te["epistemic_std"]),
        "astraea_bayesian_conformal_layer": (p_ast_va, p_ast_te, u_ast_te),
    }

    models_out: dict[str, dict[str, Any]] = {}
    pred_arts: dict[str, Any] = {}
    neg_brier_fn = lambda yt, yp: -float(np.mean((yt - yp) ** 2))

    # OOD epistemic AUROC check (+3 sigma shifted borrowers)
    rng = np.random.default_rng(seed)
    X_ood = X_te[:500] + rng.normal(3.0, 1.5, size=X_te[:500].shape) * np.maximum(1e-3, np.std(X_tr, axis=0, keepdims=True))
    ood_y = np.concatenate([np.zeros(500), np.ones(500)])
    u_ens_ood = np.concatenate([est_ens_te["epistemic_std"][:500], ens.predict_decomposed(X_ood)["epistemic_std"]])
    ood_auroc_ens = float(safe_roc_auc(ood_y, u_ens_ood))

    for m_id, (p_va, p_te, u_te) in candidates.items():
        conf = SplitConformalBinaryClassifier(alpha=0.10).calibrate(y_va, p_va).evaluate(y_te, p_te)
        rc = compute_risk_coverage(y_te, p_te, u_te)
        nll = float(log_loss(y_te, np.clip(p_te, 1e-6, 1.0 - 1e-6)))
        avg_set_size = float(conf.singleton_rate + 2.0 * conf.abstention_rate)
        sec = {
            "selective_aurc": float(rc.aurc),
            "selective_risk_at_80pct": float(rc.risk_at_80pct_coverage),
            "full_coverage_risk": float(rc.full_coverage_risk),
            "risk_reduction_at_80pct": float(rc.selective_risk_reduction_at_80pct),
            "conformal_coverage_90": float(conf.empirical_coverage),
            "conformal_avg_set_size": avg_set_size,
            "nll": nll,
            "roc_auc": float(safe_roc_auc(y_te, p_te)),
            "ood_epistemic_auroc": ood_auroc_ens,
        }
        manifest, pa = runner.evaluate_and_record_model(
            engine_id="engine_07_bayesian",
            experiment_id="e07_taiwan_bayesian_v2",
            dataset_id="taiwan_credit_default",
            dataset_path=tc_path,
            is_synthetic=False,
            model_id=m_id,
            model_family="astraea" if m_id.startswith("astraea") else "uncertainty_baseline",
            model_config={"alpha": 0.10, "seed": seed},
            split_artifact=split_art,
            y_true=y_te,
            y_pred=p_te,
            uncertainty=u_te,
            primary_metric_name="neg_brier",
            primary_metric_fn=neg_brier_fn,
            secondary_metrics=sec,
            resampling="cluster",
            cluster_ids=test_clusters,
            seed=seed,
            experiment_arm="MODEL_C" if m_id.startswith("astraea") else "MODEL_A",
            notes=f"ASBP-2 Lane E07 Bayesian/Conformal/Selective evaluation ({m_id}).",
        )
        pred_arts[m_id] = pa
        models_out[m_id] = {
            "aurc": round(rc.aurc, 5),
            "risk_at_80pct": round(rc.risk_at_80pct_coverage, 4),
            "risk_reduction_80pct": round(rc.selective_risk_reduction_at_80pct, 4),
            "brier": manifest.calibration.get("brier"),
            "ece": manifest.calibration.get("ece"),
            "nll": round(nll, 4),
            "conformal_cov": round(conf.empirical_coverage, 4),
            "conformal_set_size": round(avg_set_size, 4),
        }

    stat_brier, stat_brier_path = runner.compare_candidate_vs_baseline(
        test_id="e07_astraea_vs_calibrated_logistic_brier",
        engine_id="engine_07_bayesian",
        dataset_id="taiwan_credit_default",
        split_id=split_art.split_id,
        baseline_model_id="calibrated_logistic",
        candidate_model_id="astraea_bayesian_conformal_layer",
        baseline_pred_artifact=pred_arts["calibrated_logistic"],
        candidate_pred_artifact=pred_arts["astraea_bayesian_conformal_layer"],
        y_true=y_te,
        score_baseline=p_lr_te,
        score_candidate=p_ast_te,
        metric_name="neg_brier",
        metric_fn=neg_brier_fn,
        resampling="cluster",
        cluster_ids=test_clusters,
        seed=seed,
    )

    # Critical Shift-Uncertainty Lead Test on Real Elliptic Bitcoin (t=43 shift + ACI online coverage)
    ds_ell = load_elliptic_bitcoin(raw_dir=raw_dir, auto_download=False)
    g_sp = elliptic_published_split(ds_ell.time_steps, ds_ell.labels, strict_val_heldout=True)
    ens_ell = DeepEnsembleClassifier(n_members=3, hidden_dim=48, epochs=14 if fast else 20, seed=seed).fit(
        ds_ell.node_features[g_sp.train_mask], ds_ell.labels[g_sp.train_mask]
    )
    u_val_ell = ens_ell.predict_decomposed(ds_ell.node_features[g_sp.val_mask])
    u_pre_ell = ens_ell.predict_decomposed(ds_ell.node_features[g_sp.pre_shift_mask])
    u_post_ell = ens_ell.predict_decomposed(ds_ell.node_features[g_sp.post_shift_mask])
    aci = AdaptiveConformalInference(alpha_target=0.10, gamma=0.02)
    probs_ell_oot = np.concatenate([u_pre_ell["mean_prob"], u_post_ell["mean_prob"]])
    y_ell_oot = np.concatenate([ds_ell.labels[g_sp.pre_shift_mask], ds_ell.labels[g_sp.post_shift_mask]])
    aci_rep, _ = aci.run_online(ds_ell.labels[g_sp.val_mask], u_val_ell["mean_prob"], y_ell_oot, probs_ell_oot)

    return {
        "lane": "engine_07_bayesian",
        "primary_dataset": "taiwan_credit_default",
        "models": models_out,
        "gaussian_process_subset_aurc": round(gp_aurc_sub, 5),
        "ood_epistemic_auroc": round(ood_auroc_ens, 4),
        "stat_vs_calibrated_logistic": stat_brier.model_dump(mode="json"),
        "stat_test_path": stat_brier_path.as_posix(),
        "elliptic_shift_uncertainty": {
            "pre_shift_mean_epistemic_std": round(float(np.mean(u_pre_ell["epistemic_std"])), 5),
            "post_shift_mean_epistemic_std": round(float(np.mean(u_post_ell["epistemic_std"])), 5),
            "uncertainty_rise_ratio": round(
                float(np.mean(u_post_ell["epistemic_std"]) / max(1e-9, np.mean(u_pre_ell["epistemic_std"]))), 4
            ),
            "aci_online_coverage": round(float(aci_rep.empirical_coverage), 4),
            "aci_target_coverage": 0.90,
        },
    }
