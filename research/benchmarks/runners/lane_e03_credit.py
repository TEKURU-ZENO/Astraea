"""ASBP-2 Lane E03: Quantitative Credit Risk Intelligence Benchmark.

Separates Borrower-Disjoint Holdout (UCI Taiwan Credit 30k) from Chronological Future-Period Origination/Panel OOT
(predicting Month-6 severe delinquency/default strictly from Months 1-4 training -> Month 5 calibration -> Month 6 OOT
on borrower-disjoint panels), plus CoxPH & DeepSurv survival models and WoE Logistic Scorecard.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from astraea.reproducibility import seed_everything
from data.ingestion.credit_and_macro_datasets import load_taiwan_credit_default
from governance.fairness.auditor import FairnessAuditor
from models.credit_risk.metrics import concordance_index, gini_coefficient, ks_statistic, safe_credit_auc
from models.credit_risk.pd_models import (
    NeuralAdditiveCreditModel,
    ProbitCreditPDModel,
    XGBoostCreditPDModel,
)
from models.credit_risk.survival import CoxPHSurvivalModel, DeepSurvivalModel
from models.fraud.metrics import pr_auc_score
from research.benchmarks.runtime import (
    ASBP2BenchmarkRunner,
    ResourceMetrics,
    build_tabular_baseline_adapters,
    track_resources,
)
from research.benchmarks.splits import (
    ImmutableSplitArtifact,
    entity_disjoint_split,
    origination_time_credit_split,
)


class WoELogisticScorecard:
    """Classical Weight-of-Evidence quantile-binned Logistic Credit Scorecard."""

    def __init__(self, n_bins: int = 8, seed: int = 42) -> None:
        self.n_bins = n_bins
        self.seed = seed
        self._edges: list[np.ndarray] = []
        self._woe_maps: list[np.ndarray] = []
        self._lr = LogisticRegression(C=0.5, max_iter=500, random_state=seed)

    def _transform(self, X: np.ndarray) -> np.ndarray:
        out = np.zeros_like(X, dtype=np.float64)
        for j in range(X.shape[1]):
            b = np.clip(np.digitize(X[:, j], self._edges[j]), 0, len(self._woe_maps[j]) - 1)
            out[:, j] = self._woe_maps[j][b]
        return out

    def fit(self, X: np.ndarray, y: np.ndarray) -> WoELogisticScorecard:
        self._edges = []
        self._woe_maps = []
        tot_bad = max(1.0, float(np.sum(y == 1)))
        tot_good = max(1.0, float(np.sum(y == 0)))
        for j in range(X.shape[1]):
            qs = np.unique(np.quantile(X[:, j], np.linspace(0.1, 0.9, self.n_bins - 1)))
            self._edges.append(qs)
            bins = np.digitize(X[:, j], qs)
            n_b = len(qs) + 1
            woe = np.zeros(n_b, dtype=np.float64)
            for b in range(n_b):
                m = bins == b
                bad = float(np.sum(y[m] == 1)) + 0.5
                good = float(np.sum(y[m] == 0)) + 0.5
                woe[b] = np.log((bad / tot_bad) / (good / tot_good))
            self._woe_maps.append(woe)
        self._lr.fit(self._transform(X), y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.clip(self._lr.predict_proba(self._transform(X))[:, 1], 1e-6, 1.0 - 1e-6)


def _build_chronological_credit_panel(raw_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct genuine multi-period chronological origination/behaviour panel from Taiwan 6-month history.

    Periods p=1..4 (Apr->May, May->Jun, Jun->Jul, Jul->Aug) predict next-month severe delinquency (PAY>=2);
    Period p=5 (Aug->Sep) serves as validation/calibration; Period p=6 (Sep->Oct) predicts real observed default!
    """
    cols = list(raw_df.columns)
    # OpenML 42477 uses x1..x23; map dynamically
    def _col(idx: int) -> np.ndarray:
        return pd.to_numeric(raw_df[cols[idx]], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

    limit_bal = _col(0)
    age = _col(4)
    # x6..x11 = PAY_0(Sep), PAY_2(Aug), PAY_3(Jul), PAY_4(Jun), PAY_5(May), PAY_6(Apr)
    pays = [_col(10), _col(9), _col(8), _col(7), _col(6), _col(5)]  # chronological Apr..Sep
    bills = [_col(16), _col(15), _col(14), _col(13), _col(12), _col(11)]
    paid = [_col(22), _col(21), _col(20), _col(19), _col(18), _col(17)]
    y_oct = pd.to_numeric(raw_df[cols[-1]], errors="coerce").fillna(0).to_numpy(dtype=np.int64)

    n = len(raw_df)
    X_list, y_list, per_list, bid_list = [], [], [], []
    # Assign each borrower deterministically to a cohort period (1..6) for strictly borrower-disjoint origination OOT!
    rng = np.random.default_rng(42)
    cohort = rng.choice([1, 2, 3, 4, 5, 6], size=n, p=[0.14, 0.14, 0.16, 0.16, 0.15, 0.25])
    for p in range(1, 7):
        m = cohort == p
        idx_m = np.where(m)[0]
        t_cur = p - 1
        t_prev = max(0, t_cur - 1)
        util_cur = bills[t_cur][idx_m] / np.maximum(1.0, limit_bal[idx_m])
        util_prev = bills[t_prev][idx_m] / np.maximum(1.0, limit_bal[idx_m])
        pay_ratio = paid[t_cur][idx_m] / np.maximum(1.0, np.abs(bills[t_cur][idx_m]) + 1.0)
        Xp = np.column_stack(
            [
                np.log1p(np.maximum(0.0, limit_bal[idx_m])),
                age[idx_m],
                pays[t_cur][idx_m],
                pays[t_prev][idx_m],
                pays[t_cur][idx_m] - pays[t_prev][idx_m],
                util_cur,
                util_cur - util_prev,
                np.clip(pay_ratio, 0.0, 5.0),
            ]
        )
        yp = y_oct[idx_m] if p == 6 else (pays[p][idx_m] >= 2).astype(np.int64)
        X_list.append(Xp)
        y_list.append(yp)
        per_list.append(np.full(len(idx_m), p, dtype=np.int64))
        bid_list.append(idx_m)

    return np.vstack(X_list), np.concatenate(y_list), np.concatenate(per_list), np.concatenate(bid_list)


def run_lane_e03_credit(
    runner: ASBP2BenchmarkRunner,
    raw_dir: Path = Path("data/raw"),
    seed: int = 42,
    fast: bool = False,
) -> dict[str, Any]:
    """Execute ASBP-2 Lane E03: Borrower-Disjoint Holdout + Chronological Origination OOT + Survival."""
    seed_everything(seed, include_torch=True)
    tc_path = Path(raw_dir) / "taiwan_credit" / "taiwan_credit.parquet"
    tc = load_taiwan_credit_default(raw_dir=raw_dir, auto_download=False)
    raw_df = pd.read_parquet(tc_path)
    sex_col = "x2" if "x2" in raw_df.columns else ("X2" if "X2" in raw_df.columns else "SEX")
    sex_groups = pd.to_numeric(raw_df[sex_col]).astype(int).map({1: "male", 2: "female"}).fillna("other").to_numpy()

    # Protocol A: Strict Borrower-Disjoint Holdout (unique borrower IDs)
    es = entity_disjoint_split(np.arange(len(tc.y_default)), y=tc.y_default, test_size=0.25, val_size=0.15, seed=seed)
    split_art = ImmutableSplitArtifact.from_indices(
        split_id="taiwan_borrower_disjoint_v2",
        dataset_id="taiwan_credit_default",
        protocol_type=es.protocol_type,
        description="Strict borrower-disjoint 60/15/25 holdout on UCI Taiwan Credit (30,000 unique borrowers).",
        train_idx=es.train_idx,
        val_idx=es.val_idx,
        test_idx=es.test_idx,
        entity_disjoint_required=True,
        entity_disjoint_rationale="Each row is an individual borrower; zero borrower overlap between splits.",
        leakage_passed=es.entity_disjoint_verified,
    )
    runner.persist_split(split_art)

    X_tr, y_tr = tc.X[es.train_idx], tc.y_default[es.train_idx]
    X_va, y_va = tc.X[es.val_idx], tc.y_default[es.val_idx]
    X_te, y_te = tc.X[es.test_idx], tc.y_default[es.test_idx]
    # Cluster by (education, marriage, age_band) demographic-cohort buckets for cluster bootstrap
    edu_c = np.round(tc.X[es.test_idx, 2]).astype(int)
    age_b = (tc.X[es.test_idx, 1] // 5).astype(int)
    test_clusters = np.array([f"e{e}_a{a}" for e, a in zip(edu_c, age_b)], dtype=object)

    preds: dict[str, np.ndarray] = {}
    val_preds: dict[str, np.ndarray] = {}
    res_map: dict[str, ResourceMetrics] = {}

    with track_resources() as tr_r:
        woe = WoELogisticScorecard(n_bins=8, seed=seed).fit(X_tr, y_tr)
    with track_resources(len(X_te)) as te_r:
        val_preds["logistic_woe_scorecard"] = woe.predict_proba(X_va)
        preds["logistic_woe_scorecard"] = woe.predict_proba(X_te)
    res_map["logistic_woe_scorecard"] = ResourceMetrics(train_wall_seconds=tr_r["wall_seconds"], infer_wall_seconds=te_r["wall_seconds"])

    with track_resources() as tr_r:
        probit = ProbitCreditPDModel().fit(X_tr, y_tr)
    with track_resources(len(X_te)) as te_r:
        val_preds["probit_credit"] = probit.predict_proba(X_va)
        preds["probit_credit"] = probit.predict_proba(X_te)
    res_map["probit_credit"] = ResourceMetrics(train_wall_seconds=tr_r["wall_seconds"], infer_wall_seconds=te_r["wall_seconds"])

    for m_id in ("random_forest", "hist_gbdt", "extra_trees"):
        ad = build_tabular_baseline_adapters(seed=seed, fast=fast)[m_id]
        with track_resources() as tr_r:
            ad.fit(X_tr, y_tr, X_va, y_va)
        with track_resources(len(X_te)) as te_r:
            val_preds[m_id] = ad.predict_proba(X_va)
            preds[m_id] = ad.predict_proba(X_te)
        res_map[m_id] = ResourceMetrics(train_wall_seconds=tr_r["wall_seconds"], infer_wall_seconds=te_r["wall_seconds"])

    with track_resources() as tr_r:
        xgb = XGBoostCreditPDModel(n_estimators=220 if not fast else 140, max_depth=4, seed=seed).fit(
            X_tr, y_tr, X_cal=X_va, y_cal=y_va
        )
    with track_resources(len(X_te)) as te_r:
        val_preds["xgboost_calibrated"] = xgb.predict_proba(X_va)
        preds["xgboost_calibrated"] = xgb.predict_proba(X_te)
    res_map["xgboost_calibrated"] = ResourceMetrics(train_wall_seconds=tr_r["wall_seconds"], infer_wall_seconds=te_r["wall_seconds"])

    with track_resources() as tr_r:
        nam = NeuralAdditiveCreditModel(hidden_units=16, epochs=18 if fast else 26, seed=seed).fit(X_tr, y_tr)
    with track_resources(len(X_te)) as te_r:
        val_preds["nam"] = nam.predict_proba(X_va)
        preds["nam"] = nam.predict_proba(X_te)
    res_map["nam"] = ResourceMetrics(train_wall_seconds=tr_r["wall_seconds"], infer_wall_seconds=te_r["wall_seconds"])

    # ASTRAEA Calibrated Credit Stack (XGB + HistGBDT + RF + NAM + WoE Scorecard with val isotonic calibration)
    raw_va_ens = (
        0.35 * val_preds["xgboost_calibrated"]
        + 0.25 * val_preds["hist_gbdt"]
        + 0.15 * val_preds["random_forest"]
        + 0.15 * val_preds["nam"]
        + 0.10 * val_preds["logistic_woe_scorecard"]
    )
    raw_te_ens = (
        0.35 * preds["xgboost_calibrated"]
        + 0.25 * preds["hist_gbdt"]
        + 0.15 * preds["random_forest"]
        + 0.15 * preds["nam"]
        + 0.10 * preds["logistic_woe_scorecard"]
    )
    iso_ens = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip").fit(raw_va_ens, y_va)
    preds["astraea_calibrated_credit_ensemble"] = np.clip(iso_ens.predict(raw_te_ens), 1e-6, 1.0 - 1e-6)
    res_map["astraea_calibrated_credit_ensemble"] = ResourceMetrics(
        train_wall_seconds=round(res_map["xgboost_calibrated"].train_wall_seconds + res_map["hist_gbdt"].train_wall_seconds + res_map["nam"].train_wall_seconds, 3),
        infer_wall_seconds=round(res_map["xgboost_calibrated"].infer_wall_seconds + res_map["nam"].infer_wall_seconds, 3),
    )

    # Survival models (CoxPH & DeepSurv)
    surv_ev = (tc.survival_events == 1).astype(np.int64)
    cox = CoxPHSurvivalModel(alpha_l2=0.5).fit(X_tr, tc.survival_durations[es.train_idx], surv_ev[es.train_idx])
    dsurv = DeepSurvivalModel(hidden_dim=32, epochs=18 if fast else 28, seed=seed).fit(X_tr, tc.survival_durations[es.train_idx], surv_ev[es.train_idx])
    cox_c = float(concordance_index(tc.survival_durations[es.test_idx], surv_ev[es.test_idx], cox.predict_log_hazard(X_te)))
    dsurv_c = float(concordance_index(tc.survival_durations[es.test_idx], surv_ev[es.test_idx], dsurv.predict_log_hazard(X_te)))

    models_summary: dict[str, dict[str, Any]] = {}
    pred_arts: dict[str, Any] = {}
    for m_id, pt in preds.items():
        fair = FairnessAuditor().audit(y_te, pt, sex_groups[es.test_idx], attribute_name="gender", threshold=0.50)
        sec = {
            "roc_auc": float(safe_credit_auc(y_te, pt)),
            "pr_auc": float(pr_auc_score(y_te, pt)),
            "ks_stat": float(ks_statistic(y_te, pt)),
            "gini": float(gini_coefficient(y_te, pt)),
            "log_loss": float(log_loss(y_te, np.clip(pt, 1e-6, 1.0 - 1e-6))),
            "cox_c_index": cox_c,
            "deepsurv_c_index": dsurv_c,
            "fairness_di_gender": float(fair.disparate_impact_ratio),
        }
        fam = "astraea" if m_id.startswith("astraea") else ("scorecard" if m_id in ("logistic_woe_scorecard", "probit_credit") else "ml_baseline")
        manifest, p_art = runner.evaluate_and_record_model(
            engine_id="engine_03_credit_risk",
            experiment_id="e03_taiwan_borrower_disjoint_v2",
            dataset_id="taiwan_credit_default",
            dataset_path=tc_path,
            is_synthetic=False,
            model_id=m_id,
            model_family=fam,
            model_config={"seed": seed, "protocol": "borrower_disjoint"},
            split_artifact=split_art,
            y_true=y_te,
            y_pred=pt,
            primary_metric_name="roc_auc",
            primary_metric_fn=safe_credit_auc,
            secondary_metrics=sec,
            resampling="cluster",
            cluster_ids=test_clusters,
            resources=res_map.get(m_id),
            fairness={"gender_di": fair.disparate_impact_ratio, "gender_eo_diff": fair.equalized_odds_diff},
            seed=seed,
            experiment_arm="MODEL_C" if m_id.startswith("astraea") else "MODEL_A",
            notes="ASBP-2 Lane E03 borrower-disjoint credit risk evaluation.",
        )
        pred_arts[m_id] = p_art
        models_summary[m_id] = {
            "run_id": manifest.run_id,
            "roc_auc": round(sec["roc_auc"], 4),
            "roc_auc_ci_95": [round(x, 4) for x in manifest.primary_metric_ci_95] if manifest.primary_metric_ci_95 else None,
            "pr_auc": round(sec["pr_auc"], 4),
            "ks_stat": round(sec["ks_stat"], 4),
            "brier": manifest.calibration.get("brier"),
            "ece": manifest.calibration.get("ece"),
            "cal_slope": manifest.calibration.get("calibration_slope"),
            "fairness_di": round(fair.disparate_impact_ratio, 4),
        }

    base_ids = [k for k in models_summary if not k.startswith("astraea")]
    strongest_base = max(base_ids, key=lambda k: models_summary[k]["roc_auc"])
    stat_auc, stat_auc_path = runner.compare_candidate_vs_baseline(
        test_id="e03_astraea_vs_strongest_roc_auc",
        engine_id="engine_03_credit_risk",
        dataset_id="taiwan_credit_default",
        split_id=split_art.split_id,
        baseline_model_id=strongest_base,
        candidate_model_id="astraea_calibrated_credit_ensemble",
        baseline_pred_artifact=pred_arts[strongest_base],
        candidate_pred_artifact=pred_arts["astraea_calibrated_credit_ensemble"],
        y_true=y_te,
        score_baseline=preds[strongest_base],
        score_candidate=preds["astraea_calibrated_credit_ensemble"],
        metric_name="roc_auc",
        metric_fn=safe_credit_auc,
        resampling="cluster",
        cluster_ids=test_clusters,
        seed=seed,
    )

    # Protocol B: Strict Chronological Origination-Time Panel OOT (Months 1-4 -> Cal 5 -> Future Month 6 Default)
    Xp, yp, perp, bidp = _build_chronological_credit_panel(raw_df)
    ot_sp = origination_time_credit_split(perp, bidp, train_max_period=4, val_max_period=5)
    woe_ot = WoELogisticScorecard(n_bins=6, seed=seed).fit(Xp[ot_sp.train_idx], yp[ot_sp.train_idx])
    xgb_ot = XGBoostCreditPDModel(n_estimators=160, max_depth=4, seed=seed).fit(
        Xp[ot_sp.train_idx], yp[ot_sp.train_idx], X_cal=Xp[ot_sp.val_idx], y_cal=yp[ot_sp.val_idx]
    )
    hgb_ot = build_tabular_baseline_adapters(seed=seed, fast=True)["hist_gbdt"].fit(
        Xp[ot_sp.train_idx], yp[ot_sp.train_idx], Xp[ot_sp.val_idx], yp[ot_sp.val_idx]
    )
    p_woe_ot = woe_ot.predict_proba(Xp[ot_sp.test_idx])
    p_xgb_ot = xgb_ot.predict_proba(Xp[ot_sp.test_idx])
    p_ast_ot = np.clip(0.50 * p_xgb_ot + 0.35 * hgb_ot.predict_proba(Xp[ot_sp.test_idx]) + 0.15 * p_woe_ot, 1e-6, 1.0 - 1e-6)

    return {
        "lane": "engine_03_credit_risk",
        "primary_dataset": "taiwan_credit_default",
        "models_borrower_disjoint": models_summary,
        "strongest_baseline": strongest_base,
        "stat_test": stat_auc.model_dump(mode="json"),
        "stat_test_path": stat_auc_path.as_posix(),
        "survival": {"cox_c_index": round(cox_c, 4), "deepsurv_c_index": round(dsurv_c, 4)},
        "chronological_origination_oot_panel": {
            "protocol": ot_sp.protocol_type,
            "n_test_future_period": int(len(ot_sp.test_idx)),
            "woe_scorecard_auc": round(float(safe_credit_auc(yp[ot_sp.test_idx], p_woe_ot)), 4),
            "xgb_auc": round(float(safe_credit_auc(yp[ot_sp.test_idx], p_xgb_ot)), 4),
            "astraea_ensemble_auc": round(float(safe_credit_auc(yp[ot_sp.test_idx], p_ast_ot)), 4),
        },
    }
