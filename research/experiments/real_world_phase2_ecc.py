"""Real-world Phase 2 Benchmark: Engine 01 Fraud Intelligence on ULB European Credit Card Fraud."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from astraea.config import AstraeaConfig
from astraea.reproducibility import capture_reproducibility_manifest, seed_everything
from data.ingestion.real_datasets import load_ecc_fraud
from governance.audit.ledger import AuditLedger
from governance.model_registry.registry import ModelRegistry
from governance.policy.engine import ModelStage
from models.fraud.anomaly import IsolationFraudDetector, VAEFraudDetector
from models.fraud.metrics import (
    evaluate_fraud_predictions,
    optimize_cost_threshold,
    pr_auc_score,
)
from models.fraud.supervised import HistGBDTFraudModel, LogisticFraudBaseline, XGBoostFraudModel
from research.benchmarks.ledger import BenchmarkEntry, BenchmarkLedger, SplitProtocolMetadata
from research.benchmarks.splits import chronological_split
from research.benchmarks.statistics import paired_bootstrap_significance


def run_real_ecc_fraud_benchmark(
    raw_dir: Path = Path("data/raw"),
    seed: int = 42,
    auto_download: bool = True,
) -> dict[str, Any]:
    """Train and evaluate Engine 01 models on real European Credit Card Fraud (284,807 txns)."""
    seed_everything(seed, include_torch=True)
    cfg = AstraeaConfig.from_env()
    cfg.ensure_directories()

    fm = load_ecc_fraud(raw_dir=raw_dir, auto_download=auto_download)
    # Strict chronological split with 30-minute embargo (1800s)
    split = chronological_split(
        timestamps=fm.timestamps,
        train_ratio=0.60,
        val_ratio=0.15,
        embargo_delta=1800.0,
    )
    X_tr, y_tr = fm.X[split.train_idx], fm.y[split.train_idx]
    X_va, y_va = fm.X[split.val_idx], fm.y[split.val_idx]
    X_te, y_te = fm.X[split.test_idx], fm.y[split.test_idx]
    amts_va, amts_te = fm.amounts[split.val_idx], fm.amounts[split.test_idx]

    # 1. Fit real baselines & Engine 01 models
    logistic = LogisticFraudBaseline(C=0.5, seed=seed).fit(X_tr, y_tr)
    hist_gbdt = HistGBDTFraudModel(max_iter=150, max_depth=5, seed=seed).fit(X_tr, y_tr)
    xgb_model = XGBoostFraudModel(n_estimators=200, max_depth=5, learning_rate=0.05, seed=seed).fit(
        X_tr, y_tr, X_cal=X_va, y_cal=y_va
    )

    # Zero-day unsupervised detectors trained ONLY on normal (Class=0) transactions (subsampled for speed)
    normal_tr = X_tr[y_tr == 0]
    rng = np.random.default_rng(seed)
    sub_idx = rng.choice(len(normal_tr), size=min(25_000, len(normal_tr)), replace=False)
    iso = IsolationFraudDetector(n_estimators=120, contamination=0.002, seed=seed).fit(normal_tr[sub_idx])
    vae = VAEFraudDetector(latent_dim=8, hidden_dim=48, epochs=12, seed=seed).fit(normal_tr[sub_idx])

    # Validation predictions for threshold tuning (zero test leakage!)
    p_va_xgb = xgb_model.predict_proba(X_va)
    p_va_gbdt = hist_gbdt.predict_proba(X_va)
    p_va_log = logistic.predict_proba(X_va)
    p_va_ens = np.clip(0.65 * p_va_xgb + 0.35 * p_va_gbdt, 0.0, 1.0)

    best_thresh, _ = optimize_cost_threshold(y_va, p_va_ens, amts_va, fp_investigation_cost=10.0)

    # Out-of-time test predictions
    p_te_log = logistic.predict_proba(X_te)
    p_te_gbdt = hist_gbdt.predict_proba(X_te)
    p_te_xgb = xgb_model.predict_proba(X_te)
    s_te_iso = iso.anomaly_score(X_te)
    s_te_vae = vae.anomaly_score(X_te)
    p_te_ens = np.clip(0.65 * p_te_xgb + 0.35 * p_te_gbdt, 0.0, 1.0)

    candidates = {
        "logistic_l2_balanced": p_te_log,
        "hist_gbdt": p_te_gbdt,
        "xgboost_calibrated": p_te_xgb,
        "isolation_zeroday": s_te_iso,
        "vae_zeroday": s_te_vae,
        "engine_01_ensemble": p_te_ens,
    }
    reports = {
        name: evaluate_fraud_predictions(
            model_name=name,
            y_true=y_te,
            y_prob=probs,
            amounts=amts_te,
            threshold=best_thresh,
            k_alerts=100,
            fp_investigation_cost=10.0,
            n_bootstrap=200,
            seed=seed,
        )
        for name, probs in candidates.items()
    }

    sig_vs_logistic = paired_bootstrap_significance(
        y_te, p_te_log, p_te_ens, pr_auc_score, n_bootstrap=300, seed=seed
    )

    # Log official REAL-WORLD (is_synthetic=False) benchmark entry & promote validated model
    audit = AuditLedger(cfg.audit_db_path)
    ledger = BenchmarkLedger(cfg.benchmark_db_path)
    registry = ModelRegistry(cfg.model_registry_db_path, audit_ledger=audit)

    ens_rep = reports["engine_01_ensemble"]
    manifest = capture_reproducibility_manifest(
        seed=seed,
        config={"dataset": "ecc_fraud", "model": "engine_01_ensemble", "embargo_sec": 1800.0},
    )
    entry = BenchmarkEntry(
        engine_id="engine_01_fraud",
        model_name="engine_01_ecc_real_ensemble",
        experiment_arm="MODEL_A",
        dataset_id="ecc_fraud",
        dataset_version="openml_1597",
        is_synthetic=False,
        primary_metric_name="pr_auc",
        primary_metric_value=ens_rep.pr_auc,
        primary_metric_ci=(ens_rep.pr_auc_ci.lower, ens_rep.pr_auc_ci.upper),
        metrics={
            "pr_auc": ens_rep.pr_auc,
            "roc_auc": ens_rep.roc_auc,
            "recall_at_100": ens_rep.recall_at_k,
            "precision_at_100": ens_rep.precision_at_k,
            "cost_savings_ratio": ens_rep.cost_savings_ratio,
        },
        calibration_ece=ens_rep.calibration.ece,
        calibration_brier=ens_rep.calibration.brier_score,
        p_value_vs_baseline=sig_vs_logistic.p_value_two_sided,
        split_protocol=SplitProtocolMetadata(
            split_type="chronological_oot",
            embargo_delta=1800.0,
            entity_disjoint=False,
            out_of_time_verified=True,
        ),
        leakage_check_passed=split.leakage_report.passed,
        reproducibility=manifest,
        notes="Real ULB European Credit Card Fraud OOT benchmark (284,807 txns).",
    )
    run_id = ledger.record(entry)

    mdl = registry.register(
        name="astraea_fraud_ecc_real",
        version=f"1.0.{run_id[-4:]}",
        engine_id="engine_01_fraud",
        config_hash=manifest.config_hash,
        actor="phase2_real_benchmark",
        is_synthetic_only=False,
    )
    registry.promote(
        model_id=mdl.model_id,
        target_stage=ModelStage.VALIDATED,
        benchmark=entry,
        actor="phase2_real_benchmark",
        claims_real_world_validity=True,
    )

    return {
        "dataset": "ecc_fraud",
        "n_total": len(fm.y),
        "n_train": len(split.train_idx),
        "n_val": len(split.val_idx),
        "n_test": len(split.test_idx),
        "test_fraud_count": int(np.sum(y_te == 1)),
        "reports": {k: v.model_dump() for k, v in reports.items()},
        "ensemble_vs_logistic": sig_vs_logistic.model_dump(),
        "benchmark_run_id": run_id,
        "model_id": mdl.model_id,
    }


if __name__ == "__main__":
    res = run_real_ecc_fraud_benchmark()
    print(
        f"=== REAL-WORLD Phase 2 Benchmark: ULB European Credit Card Fraud "
        f"(N={res['n_total']:,}, OOT test={res['n_test']:,}, OOT frauds={res['test_fraud_count']}) ==="
    )
    for name, r in res["reports"].items():
        ci = r["pr_auc_ci"]
        print(
            f"  [{name:22s}] PR-AUC={r['pr_auc']:.4f} (95% CI [{ci['lower']:.4f}, {ci['upper']:.4f}]) "
            f"ROC-AUC={r['roc_auc']:.4f} Rec@100={r['recall_at_k']:.3f} "
            f"Savings={r['cost_savings_ratio']:.3f} ECE={r['calibration']['ece']:.4f}"
        )
    sig = res["ensemble_vs_logistic"]
    print(
        f"  [Paired Bootstrap: Ensemble vs Logistic] delta_PR-AUC={sig['delta_b_minus_a']:+.4f}, "
        f"p={sig['p_value_two_sided']:.4f}, significant={sig['significant_at_05']}"
    )
    print(f"  Logged real-world BenchmarkEntry: {res['benchmark_run_id']} | ModelRegistry: {res['model_id']}")
