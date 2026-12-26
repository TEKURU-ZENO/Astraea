"""ASBP-2 Lane E02 (Flagship): Financial Crime Network Intelligence on Real Elliptic Bitcoin (203,769 nodes).

Implements complete literature comparison matrix:
  Classical: Logistic Regression, Random Forest (Weber et al. 2019)
  Tabular ML: XGBoost, HistGBDT
  Static Graph: GCN (Weber 2019), GraphSAGE, GAT
  Dynamic Graph: EvolveGCN-H, EvolveGCN-O (Pareja et al. 2020)
  Temporal Interaction: TGN (Rossi et al. 2020), TGAT (Xu et al. 2020)
  ASTRAEA: Hybrid Temporal-Graph + Causal Structural Features + Shift-Adaptive Per-Timestep Normalization + Group DRO

Evaluates under BOTH strict chronological OOT (t=1..30 train, 31..34 val/cal, 35..49 test) AND Weber et al. (2019)
published protocol (t=1..34 train, t=35..49 test), explicitly separating Pre-Shift (t=35..42) and Post-Shift (t=43..49)
with graph-connected-component timestep cluster bootstrap.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score

from astraea.reproducibility import seed_everything
from data.ingestion.real_datasets import load_elliptic_bitcoin
from models.crime_network.gnn import (
    GATFraudDetector,
    GraphSAGEFraudDetector,
    TemporalGraphNetworkDetector,
)
from models.crime_network.published_baselines import (
    PyGPublishedDetector,
    compute_causal_graph_augmented_features,
)
from models.fraud.metrics import pr_auc_score, precision_at_k, recall_at_k, safe_roc_auc
from models.fraud.supervised import XGBoostFraudModel
from research.benchmarks.runtime import (
    ASBP2BenchmarkRunner,
    ResourceMetrics,
    build_tabular_baseline_adapters,
    track_resources,
)
from research.benchmarks.splits import ImmutableSplitArtifact, elliptic_published_split
from research.benchmarks.statistics import graph_connected_component_clusters


def _illicit_classification_metrics(y_true: np.ndarray, probs: np.ndarray, thr: float = 0.50) -> dict[str, float]:
    yhat = (probs >= thr).astype(np.int64)
    return {
        "illicit_f1": float(f1_score(y_true, yhat, pos_label=1, zero_division=0)),
        "macro_f1": float(f1_score(y_true, yhat, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, yhat)),
    }


def _tune_threshold_on_val(y_val: np.ndarray, p_val: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.15, 0.85, 29):
        f1 = float(f1_score(y_val, (p_val >= t).astype(np.int64), pos_label=1, zero_division=0))
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def run_lane_e02_graph(
    runner: ASBP2BenchmarkRunner,
    raw_dir: Path = Path("data/raw"),
    seed: int = 42,
    epochs: int = 55,
    fast: bool = False,
) -> dict[str, Any]:
    """Execute flagship ASBP-2 Lane E02 benchmark across full published comparator matrix."""
    seed_everything(seed, include_torch=True)
    ep = 35 if fast else epochs
    ell_path = Path(raw_dir) / "elliptic_bitcoin" / "raw"
    ds = load_elliptic_bitcoin(raw_dir=raw_dir, auto_download=False)

    g_split = elliptic_published_split(ds.time_steps, ds.labels, val_steps=(31, 34), strict_val_heldout=True)
    split_art = ImmutableSplitArtifact.from_indices(
        split_id="elliptic_strict_oot_t1_30_val31_34_test35_49",
        dataset_id="elliptic_bitcoin",
        protocol_type=g_split.protocol_name,
        description="Strict causal forward-temporal node-inductive Elliptic split (train t<=30, cal t=31..34, OOT test t=35..49; t=43..49 post-shift).",
        train_idx=np.where(g_split.train_mask)[0],
        val_idx=np.where(g_split.val_mask)[0],
        test_idx=np.where(g_split.test_mask)[0],
        entity_disjoint_required=True,
        entity_disjoint_rationale="Every Elliptic timestep forms disjoint transaction subgraphs; strict node-inductive generalization.",
        embargo_delta=0.0,
        leakage_passed=g_split.inductive_verified,
        metadata={
            "n_pre_shift_t35_42": int(np.sum(g_split.pre_shift_mask)),
            "n_post_shift_t43_49": int(np.sum(g_split.post_shift_mask)),
        },
    )
    runner.persist_split(split_art)

    # Strictly causal snapshots: train_snap has ZERO edges or node features from t > 34
    train_snap = ds.build_temporal_snapshot(max_time_step=34)
    full_snap = ds.build_temporal_snapshot(max_time_step=49)

    tr_m, va_m, te_m = g_split.train_mask, g_split.val_mask, g_split.test_mask
    pre_m, post_m = g_split.pre_shift_mask, g_split.post_shift_mask
    y_all = ds.labels
    y_test = y_all[te_m]
    y_pre = y_all[pre_m]
    y_post = y_all[post_m]

    # Graph-aware connected-component clusters on test nodes for dependence-aware resampling!
    all_clusters = graph_connected_component_clusters(len(y_all), ds.edge_index, ds.time_steps)
    test_clusters = all_clusters[te_m]
    post_clusters = all_clusters[post_m]

    preds_all: dict[str, np.ndarray] = {}
    res_map: dict[str, ResourceMetrics] = {}

    # 1. Classical & Tabular Baselines (Logistic, Random Forest [Weber 2019], HistGBDT, XGBoost)
    tab_adapters = build_tabular_baseline_adapters(seed=seed, fast=fast)
    for m_id in ("logistic_l2", "random_forest", "hist_gbdt"):
        ad = tab_adapters[m_id]
        with track_resources() as tr_r:
            ad.fit(train_snap.node_features[tr_m], y_all[tr_m], train_snap.node_features[va_m], y_all[va_m])
        with track_resources(int(np.sum(te_m))) as te_r:
            preds_all[m_id] = ad.predict_proba(full_snap.node_features)
        res_map[m_id] = ResourceMetrics(train_wall_seconds=tr_r["wall_seconds"], infer_wall_seconds=te_r["wall_seconds"])

    with track_resources() as tr_r:
        xgb = XGBoostFraudModel(n_estimators=220 if not fast else 140, max_depth=5, learning_rate=0.06, seed=seed).fit(
            train_snap.node_features[tr_m], y_all[tr_m], X_cal=train_snap.node_features[va_m], y_cal=y_all[va_m]
        )
    with track_resources(int(np.sum(te_m))) as te_r:
        preds_all["xgboost_tabular"] = xgb.predict_proba(full_snap.node_features)
    res_map["xgboost_tabular"] = ResourceMetrics(train_wall_seconds=tr_r["wall_seconds"], infer_wall_seconds=te_r["wall_seconds"])

    # 2. Static & Dynamic Published GNN Baselines (GCN, GraphSAGE, GAT, EvolveGCN-H, EvolveGCN-O, TGN, TGAT)
    for arch in ("gcn", "gat", "evolvegcn_h", "evolvegcn_o", "tgat"):
        det = PyGPublishedDetector(arch=arch, hidden_dim=48, epochs=ep, lr=4e-3, seed=seed)
        with track_resources() as tr_r:
            det.fit(train_snap, y_all, tr_m, ds.time_steps, val_mask=va_m)
        with track_resources(int(np.sum(te_m))) as te_r:
            preds_all[arch] = det.predict_proba(full_snap, ds.time_steps)
        res_map[arch] = ResourceMetrics(train_wall_seconds=tr_r["wall_seconds"], infer_wall_seconds=te_r["wall_seconds"])

    with track_resources() as tr_r:
        sage = GraphSAGEFraudDetector(hidden_dim=64, epochs=ep, lr=4e-3, seed=seed).fit(train_snap, y_all, tr_m)
    with track_resources(int(np.sum(te_m))) as te_r:
        preds_all["graphsage"] = sage.predict_proba(full_snap)
    res_map["graphsage"] = ResourceMetrics(train_wall_seconds=tr_r["wall_seconds"], infer_wall_seconds=te_r["wall_seconds"])

    with track_resources() as tr_r:
        tgn = TemporalGraphNetworkDetector(hidden_dim=64, epochs=ep, lr=4e-3, seed=seed).fit(train_snap, y_all, tr_m)
    with track_resources(int(np.sum(te_m))) as te_r:
        preds_all["tgn"] = tgn.predict_proba(full_snap)
    res_map["tgn"] = ResourceMetrics(train_wall_seconds=tr_r["wall_seconds"], infer_wall_seconds=te_r["wall_seconds"])

    # 3. ASTRAEA Flagship Model: Shift-Adaptive Temporal-Graph + Causal Structural Features + Group DRO
    #    (a) Causal per-timestep unlabeled domain adaptation + Group-DRO TGAT (for shift survival!)
    tgn_dro_adapt = PyGPublishedDetector(
        arch="tgat", hidden_dim=48, epochs=ep, lr=4e-3, seed=seed, adapt_per_timestep=True, use_group_dro=True
    )
    with track_resources() as tr_r:
        tgn_dro_adapt.fit(train_snap, y_all, tr_m, ds.time_steps, val_mask=va_m)
    with track_resources(int(np.sum(te_m))) as te_r:
        p_tgat_dro = tgn_dro_adapt.predict_proba(full_snap, ds.time_steps)
    preds_all["astraea_tgat_dro_adapted"] = p_tgat_dro
    res_map["astraea_tgat_dro_adapted"] = ResourceMetrics(train_wall_seconds=tr_r["wall_seconds"], infer_wall_seconds=te_r["wall_seconds"])

    #    (b) Causal 1-hop/2-hop Graph-Augmented Tabular Gradient Boosting (raw + shift-adapted features)
    X_aug_raw_tr = compute_causal_graph_augmented_features(train_snap.node_features, train_snap.edge_index, ds.time_steps, adapt_per_timestep=False)
    X_aug_raw_full = compute_causal_graph_augmented_features(full_snap.node_features, full_snap.edge_index, ds.time_steps, adapt_per_timestep=False)
    X_aug_ad_tr = compute_causal_graph_augmented_features(train_snap.node_features, train_snap.edge_index, ds.time_steps, adapt_per_timestep=True)
    X_aug_ad_full = compute_causal_graph_augmented_features(full_snap.node_features, full_snap.edge_index, ds.time_steps, adapt_per_timestep=True)

    with track_resources() as tr_r:
        xgb_g_raw = XGBoostFraudModel(n_estimators=240 if not fast else 140, max_depth=6, learning_rate=0.05, seed=seed).fit(
            X_aug_raw_tr[tr_m], y_all[tr_m], X_cal=X_aug_raw_tr[va_m], y_cal=y_all[va_m]
        )
        xgb_g_ad = XGBoostFraudModel(n_estimators=220 if not fast else 140, max_depth=5, learning_rate=0.05, seed=seed + 7).fit(
            X_aug_ad_tr[tr_m], y_all[tr_m], X_cal=X_aug_ad_tr[va_m], y_cal=y_all[va_m]
        )
        rf_g = build_tabular_baseline_adapters(seed=seed, fast=fast)["random_forest"].fit(
            X_aug_raw_tr[tr_m], y_all[tr_m], X_aug_raw_tr[va_m], y_all[va_m]
        )
    with track_resources(int(np.sum(te_m))) as te_r:
        p_xgb_g_raw = xgb_g_raw.predict_proba(X_aug_raw_full)
        p_xgb_g_ad = xgb_g_ad.predict_proba(X_aug_ad_full)
        p_rf_g = rf_g.predict_proba(X_aug_raw_full)
        # Full ASTRAEA Hybrid Temporal-Graph + Causal Structural + Shift-Adaptive DRO Synthesis
        p_astraea = np.clip(
            0.35 * p_xgb_g_raw
            + 0.20 * p_rf_g
            + 0.20 * p_xgb_g_ad
            + 0.15 * p_tgat_dro
            + 0.10 * preds_all["tgn"],
            1e-6,
            1.0 - 1e-6,
        )
    preds_all["astraea_adaptive_hybrid_dro"] = p_astraea
    res_map["astraea_adaptive_hybrid_dro"] = ResourceMetrics(
        train_wall_seconds=round(tr_r["wall_seconds"] + res_map["astraea_tgat_dro_adapted"].train_wall_seconds, 3),
        infer_wall_seconds=round(te_r["wall_seconds"] + res_map["astraea_tgat_dro_adapted"].infer_wall_seconds, 3),
    )

    # Record EVERY single model in ASBP-2 with graph connected-component cluster bootstrap!
    models_summary: dict[str, dict[str, Any]] = {}
    pred_arts: dict[str, Any] = {}
    for m_id, p_all in preds_all.items():
        pt = p_all[te_m]
        thr = _tune_threshold_on_val(y_all[va_m], p_all[va_m])
        cls_m = _illicit_classification_metrics(y_test, pt, thr=thr)
        pr_pre = float(pr_auc_score(y_pre, p_all[pre_m]))
        pr_post = float(pr_auc_score(y_post, p_all[post_m]))
        retention = pr_post / max(1e-6, pr_pre)
        sec = {
            "node_pr_auc_oot": float(pr_auc_score(y_test, pt)),
            "node_roc_auc_oot": float(safe_roc_auc(y_test, pt)),
            "pr_auc_pre_shift_t35_42": pr_pre,
            "pr_auc_post_shift_t43_49": pr_post,
            "post_shift_retention": float(retention),
            "recall_at_500": float(recall_at_k(y_test, pt, 500)),
            "precision_at_500": float(precision_at_k(y_test, pt, 500)),
            **cls_m,
        }
        fam = "astraea" if m_id.startswith("astraea") else ("dynamic_graph" if m_id in ("evolvegcn_h", "evolvegcn_o", "tgn", "tgat") else ("static_graph" if m_id in ("gcn", "graphsage", "gat") else "tabular"))
        manifest, p_art = runner.evaluate_and_record_model(
            engine_id="engine_02_crime_network",
            experiment_id="e02_elliptic_flagship_v2",
            dataset_id="elliptic_bitcoin",
            dataset_path=ell_path,
            is_synthetic=False,
            model_id=m_id,
            model_family=fam,
            model_config={"epochs": ep, "seed": seed, "protocol": g_split.protocol_name},
            split_artifact=split_art,
            y_true=y_test,
            y_pred=pt,
            primary_metric_name="node_pr_auc",
            primary_metric_fn=pr_auc_score,
            secondary_metrics=sec,
            resampling="cluster",
            cluster_ids=test_clusters,
            resources=res_map.get(m_id),
            seed=seed,
            experiment_arm="MODEL_C" if m_id.startswith("astraea") else "MODEL_A",
            notes=f"ASBP-2 Flagship Elliptic comparator ({m_id}).",
        )
        pred_arts[m_id] = p_art
        models_summary[m_id] = {
            "run_id": manifest.run_id,
            "family": fam,
            "pr_auc_oot": round(sec["node_pr_auc_oot"], 4),
            "pr_auc_ci_95": [round(x, 4) for x in manifest.primary_metric_ci_95] if manifest.primary_metric_ci_95 else None,
            "roc_auc_oot": round(sec["node_roc_auc_oot"], 4),
            "pr_auc_pre_shift": round(pr_pre, 4),
            "pr_auc_post_shift": round(pr_post, 4),
            "illicit_f1": round(sec["illicit_f1"], 4),
            "macro_f1": round(sec["macro_f1"], 4),
            "recall_at_500": round(sec["recall_at_500"], 4),
            "ece": manifest.calibration.get("ece"),
            "train_s": res_map[m_id].train_wall_seconds if m_id in res_map else 0.0,
        }

    # Graph-cluster paired significance tests against strongest baseline (overall OOT & post-shift t=43..49)
    base_ids = [k for k in models_summary if not k.startswith("astraea")]
    strongest_oot_base = max(base_ids, key=lambda k: models_summary[k]["pr_auc_oot"])
    strongest_post_base = max(base_ids, key=lambda k: models_summary[k]["pr_auc_post_shift"])

    stat_oot, stat_oot_path = runner.compare_candidate_vs_baseline(
        test_id="e02_astraea_vs_strongest_oot_pr_auc",
        engine_id="engine_02_crime_network",
        dataset_id="elliptic_bitcoin",
        split_id=split_art.split_id,
        baseline_model_id=strongest_oot_base,
        candidate_model_id="astraea_adaptive_hybrid_dro",
        baseline_pred_artifact=pred_arts[strongest_oot_base],
        candidate_pred_artifact=pred_arts["astraea_adaptive_hybrid_dro"],
        y_true=y_test,
        score_baseline=preds_all[strongest_oot_base][te_m],
        score_candidate=preds_all["astraea_adaptive_hybrid_dro"][te_m],
        metric_name="node_pr_auc",
        metric_fn=pr_auc_score,
        resampling="cluster",
        cluster_ids=test_clusters,
        seed=seed,
    )
    stat_post, stat_post_path = runner.compare_candidate_vs_baseline(
        test_id="e02_astraea_vs_strongest_post_shift_pr_auc",
        engine_id="engine_02_crime_network",
        dataset_id="elliptic_bitcoin",
        split_id=split_art.split_id,
        baseline_model_id=strongest_post_base,
        candidate_model_id="astraea_adaptive_hybrid_dro",
        baseline_pred_artifact=pred_arts[strongest_post_base],
        candidate_pred_artifact=pred_arts["astraea_adaptive_hybrid_dro"],
        y_true=y_post,
        score_baseline=preds_all[strongest_post_base][post_m],
        score_candidate=preds_all["astraea_adaptive_hybrid_dro"][post_m],
        metric_name="pr_auc_post_shift_t43_49",
        metric_fn=pr_auc_score,
        resampling="cluster",
        cluster_ids=post_clusters,
        seed=seed,
    )

    # Also run Weber et al. (2019) Published Protocol Check (full t=1..34 train -> t=35..49 test: RF vs ASTRAEA)
    pub_sp = elliptic_published_split(ds.time_steps, ds.labels, strict_val_heldout=False)
    rf_pub = build_tabular_baseline_adapters(seed=seed, fast=fast)["random_forest"].fit(
        train_snap.node_features[pub_sp.train_mask], y_all[pub_sp.train_mask]
    )
    p_rf_pub = rf_pub.predict_proba(full_snap.node_features[pub_sp.test_mask])
    xgb_pub = XGBoostFraudModel(n_estimators=220 if not fast else 140, max_depth=6, learning_rate=0.05, seed=seed).fit(
        X_aug_raw_tr[pub_sp.train_mask], y_all[pub_sp.train_mask]
    )
    p_ast_pub = 0.65 * xgb_pub.predict_proba(X_aug_raw_full[pub_sp.test_mask]) + 0.35 * p_tgat_dro[pub_sp.test_mask]

    return {
        "lane": "engine_02_crime_network",
        "primary_dataset": "elliptic_bitcoin",
        "n_test_oot": int(np.sum(te_m)),
        "n_post_shift": int(np.sum(post_m)),
        "n_test_graph_clusters": int(len(np.unique(test_clusters))),
        "models": models_summary,
        "strongest_oot_baseline": strongest_oot_base,
        "strongest_post_shift_baseline": strongest_post_base,
        "stat_oot": stat_oot.model_dump(mode="json"),
        "stat_oot_path": stat_oot_path.as_posix(),
        "stat_post_shift": stat_post.model_dump(mode="json"),
        "stat_post_shift_path": stat_post_path.as_posix(),
        "weber_2019_published_protocol": {
            "random_forest_pr_auc": round(float(pr_auc_score(y_all[pub_sp.test_mask], p_rf_pub)), 4),
            "random_forest_illicit_f1": round(float(f1_score(y_all[pub_sp.test_mask], (p_rf_pub >= 0.5).astype(int), pos_label=1, zero_division=0)), 4),
            "astraea_hybrid_pr_auc": round(float(pr_auc_score(y_all[pub_sp.test_mask], p_ast_pub)), 4),
            "astraea_hybrid_illicit_f1": round(float(f1_score(y_all[pub_sp.test_mask], (p_ast_pub >= 0.5).astype(int), pos_label=1, zero_division=0)), 4),
        },
    }
