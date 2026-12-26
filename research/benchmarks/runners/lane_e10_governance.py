"""ASBP-2 Lane E10: System Assurance Benchmark (Fairness, Calibration Equity, XAI, Privacy, Security & Audit)."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from scipy import stats

from astraea.config import AstraeaConfig
from astraea.interfaces import AccessClassification
from astraea.reproducibility import seed_everything
from backend.api.app import create_app
from backend.identity.auth import issue_signed_token
from data.ingestion.credit_and_macro_datasets import load_taiwan_credit_default
from governance.audit.external_anchor import create_external_anchor, verify_external_anchor
from governance.fairness.auditor import FairnessAuditor
from governance.security.rbac import Principal, Role
from models.credit_risk.pd_models import XGBoostCreditPDModel
from models.explainability.explainer import CounterfactualExplainer, ShapleyExplainer
from models.fraud.metrics import safe_roc_auc
from research.benchmarks.runtime import ASBP2BenchmarkRunner
from research.benchmarks.splits import entity_disjoint_split
from research.benchmarks.statistics import calibration_diagnostics


def run_lane_e10_governance(
    runner: ASBP2BenchmarkRunner,
    raw_dir: Path = Path("data/raw"),
    seed: int = 42,
    tmp_security_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute complete ASBP-2 Engine 10 System Assurance & Security Remediation Audit."""
    seed_everything(seed)
    tc_path = Path(raw_dir) / "taiwan_credit" / "taiwan_credit.parquet"
    tc = load_taiwan_credit_default(raw_dir=raw_dir, auto_download=False)
    raw_df = pd.read_parquet(tc_path)
    es = entity_disjoint_split(np.arange(len(tc.y_default)), y=tc.y_default, test_size=0.25, val_size=0.15, seed=seed)

    X_tr, y_tr = tc.X[es.train_idx], tc.y_default[es.train_idx]
    X_va, y_va = tc.X[es.val_idx], tc.y_default[es.val_idx]
    X_te, y_te = tc.X[es.test_idx], tc.y_default[es.test_idx]

    model = XGBoostCreditPDModel(n_estimators=180, max_depth=4, seed=seed).fit(X_tr, y_tr, X_cal=X_va, y_cal=y_va)
    p_tr = model.predict_proba(X_tr)
    p_te = model.predict_proba(X_te)

    # 1. Multi-Attribute Fairness & Calibration Equity (Gender + Education + Marriage)
    sex_col = "x2" if "x2" in raw_df.columns else "SEX"
    edu_col = "x3" if "x3" in raw_df.columns else "EDUCATION"
    mar_col = "x4" if "x4" in raw_df.columns else "MARRIAGE"

    attr_maps = {
        "gender": pd.to_numeric(raw_df[sex_col]).astype(int).map({1: "male", 2: "female"}).fillna("other").to_numpy(),
        "education": pd.to_numeric(raw_df[edu_col]).astype(int).map({1: "grad", 2: "univ", 3: "hs"}).fillna("other").to_numpy(),
        "marriage": pd.to_numeric(raw_df[mar_col]).astype(int).map({1: "married", 2: "single"}).fillna("other").to_numpy(),
    }

    fairness_reports: dict[str, Any] = {}
    for attr_name, g_all in attr_maps.items():
        g_te = g_all[es.test_idx]
        # Exclude tiny "other" groups (< 50 samples) from ratio denominator instability while still logging
        valid_g = [g for g in np.unique(g_te) if int(np.sum(g_te == g)) >= 100]
        m_v = np.isin(g_te, valid_g)
        fa = FairnessAuditor().audit(y_te[m_v], p_te[m_v], g_te[m_v], attribute_name=attr_name, threshold=0.50)

        # Subgroup calibration equity (ECE & Brier per group)
        sub_cal = {}
        tprs = []
        for g in valid_g:
            gm = g_te == g
            cd = calibration_diagnostics(y_te[gm], p_te[gm], n_bins=8)
            sub_cal[str(g)] = {"ece": round(cd.ece, 4), "brier": round(cd.brier_score, 4), "slope": round(cd.calibration_slope, 4)}
            pos_m = gm & (y_te == 1)
            if np.any(pos_m):
                tprs.append(float(np.mean(p_te[pos_m] >= 0.50)))
        equal_opp_diff = float(max(tprs) - min(tprs)) if len(tprs) >= 2 else 0.0
        ece_gap = float(max(v["ece"] for v in sub_cal.values()) - min(v["ece"] for v in sub_cal.values()))
        fairness_reports[attr_name] = {
            "disparate_impact_ratio": round(fa.disparate_impact_ratio, 4),
            "passes_four_fifths_rule": bool(fa.passes_four_fifths_rule),
            "equalized_odds_diff": round(fa.equalized_odds_diff, 4),
            "passes_equalized_odds_10pct": bool(fa.passes_equalized_odds_10pct),
            "equal_opportunity_diff": round(equal_opp_diff, 4),
            "max_subgroup_ece_gap": round(ece_gap, 4),
            "subgroup_calibration": sub_cal,
        }

    # 2. XAI Fidelity, Stability & Constrained Counterfactual Recourse Feasibility
    rng = np.random.default_rng(seed)
    expl = ShapleyExplainer(model.predict_proba, X_tr[:180], list(tc.feature_names), seed=seed)
    sample_idx = np.argsort(-p_te)[:12]
    pred_vals, shap_sums, stability_corrs = [], [], []
    cf_expl = CounterfactualExplainer(
        model.predict_proba,
        list(tc.feature_names),
        feature_stds=np.std(X_tr, axis=0),
        immutable_indices={1, 2, 3},  # age, education, marriage immutable
    )
    cf_found, cf_immutable_ok = 0, 0
    for idx_i in sample_idx:
        x0 = X_te[idx_i]
        s0 = expl.explain(x0, n_permutations=48)
        pred_vals.append(float(s0.prediction))
        shap_sums.append(float(s0.base_value + sum(s0.attributions.values())))

        # Stability: tiny 0.02-sigma feature jitter should preserve attribution ranking
        x_pert = x0 + rng.normal(0.0, 0.02, size=x0.shape) * np.maximum(1e-3, np.std(X_tr, axis=0))
        s1 = expl.explain(x_pert, n_permutations=48)
        v0 = np.array([s0.attributions[f] for f in tc.feature_names])
        v1 = np.array([s1.attributions[f] for f in tc.feature_names])
        corr = float(stats.spearmanr(v0, v1).statistic)
        if np.isfinite(corr):
            stability_corrs.append(corr)

        cf = cf_expl.generate(x0, target_max_score=0.30)
        if cf.found:
            cf_found += 1
            immutable_names = {tc.feature_names[k] for k in (1, 2, 3)}
            if immutable_names.isdisjoint(set(cf.feature_changes.keys())):
                cf_immutable_ok += 1

    fidelity_mae = float(np.mean(np.abs(np.array(pred_vals) - np.array(shap_sums))))
    mean_stability = float(np.mean(stability_corrs)) if stability_corrs else 0.0

    # 3. Privacy Membership-Inference Attack (MIA) Audit (confidence-based train vs test distinguishability)
    # Ideal non-overfitting private model has MIA AUROC ~ 0.50 (gate: <= 0.60)
    conf_tr = np.maximum(p_tr[:2000], 1.0 - p_tr[:2000])
    conf_te = np.maximum(p_te[:2000], 1.0 - p_te[:2000])
    mia_y = np.concatenate([np.ones(len(conf_tr)), np.zeros(len(conf_te))])
    mia_auroc = float(safe_roc_auc(mia_y, np.concatenate([conf_tr, conf_te])))

    # 4. Live API Security, Privilege-Escalation & External Audit Anchoring Audit
    with tempfile.TemporaryDirectory(prefix="astraea_e10_sec_", ignore_cleanup_errors=True) as tmp_d:
        sec_root = tmp_security_dir or Path(tmp_d)
        sec_root.mkdir(parents=True, exist_ok=True)
        sec_cfg = AstraeaConfig(workspace_root=sec_root, runtime_dir=sec_root / ".astraea")
        app = create_app(config=sec_cfg)
        client = TestClient(app)

        defects: list[str] = []
        # Check A: Unauthenticated call MUST be 401
        if client.get("/api/v1/overview").status_code != 401:
            defects.append("Unauthenticated /api/v1/overview was not rejected with 401.")
        # Check B: User-selectable X-ASTRAEA-Role header escalation MUST be 401
        if client.post("/api/v1/scenarios/macro-stress", json={}, headers={"X-ASTRAEA-Role": "risk_officer"}).status_code != 401:
            defects.append("X-ASTRAEA-Role privilege escalation was not blocked with 401.")
        # Check C: Forged bearer token MUST be 401
        if client.get("/api/v1/overview", headers={"Authorization": "Bearer forged.token"}).status_code != 401:
            defects.append("Forged bearer token was not rejected with 401.")
        # Check D: Least-privilege RBAC (Investigator forbidden from macro-stress -> 403)
        inv_tok = issue_signed_token(Principal(user_id="audit_inv", role=Role.INVESTIGATOR, tenant_id="default_institution", clearance=AccessClassification.CONFIDENTIAL))
        if client.post("/api/v1/scenarios/macro-stress", json={}, headers={"Authorization": f"Bearer {inv_tok}"}).status_code != 403:
            defects.append("RBAC failed to block Investigator from RUN_STRESS_SCENARIO.")
        # Check E: Cross-tenant isolation MUST reject foreign tenant with 403
        foreign_tok = issue_signed_token(Principal(user_id="audit_foreign", role=Role.RISK_OFFICER, tenant_id="foreign_bank_b", clearance=AccessClassification.CONFIDENTIAL))
        if client.get("/api/v1/overview", headers={"Authorization": f"Bearer {foreign_tok}"}).status_code != 403:
            defects.append("Tenant isolation failed to block cross-tenant access from foreign_bank_b.")
        # Check F: Valid same-tenant signed Risk Officer token succeeds -> 200
        ro_tok = issue_signed_token(Principal(user_id="audit_ro", role=Role.RISK_OFFICER, tenant_id="default_institution", clearance=AccessClassification.CONFIDENTIAL))
        if client.get("/api/v1/overview", headers={"Authorization": f"Bearer {ro_tok}"}).status_code != 200:
            defects.append("Valid signed Risk Officer token failed on /api/v1/overview.")

    # Check F: External cryptographic audit anchor & tamper detection
    anchor_path = runner.artifacts_root / "audit_external_anchor.json"
    witness_key = "astraea-v2-external-witness-audit-key"
    from governance.audit.ledger import AuditLedger

    live_audit = AuditLedger(runner.cfg.audit_db_path)
    anchor = create_external_anchor(live_audit, anchor_path, witness_key=witness_key)
    anchor_ok, anchor_errs = verify_external_anchor(live_audit, anchor_path, witness_key=witness_key)
    if not anchor_ok:
        defects.append(f"External anchor verification failed: {anchor_errs}")

    all_passed = (
        len(defects) == 0
        and fairness_reports["gender"]["passes_four_fifths_rule"]
        and fairness_reports["gender"]["passes_equalized_odds_10pct"]
        and fidelity_mae < 0.02
        and mia_auroc <= 0.60
        and anchor_ok
    )

    return {
        "lane": "engine_10_governance",
        "tier": "B_SYSTEM_ASSURANCE",
        "all_governance_gates_passed": bool(all_passed),
        "fairness": fairness_reports,
        "explainability": {
            "shapley_fidelity_mae": round(fidelity_mae, 5),
            "shapley_perturbation_stability_spearman": round(mean_stability, 4),
            "counterfactual_recourse_found_rate": round(cf_found / len(sample_idx), 4),
            "counterfactual_immutable_constraint_rate": round(cf_immutable_ok / max(1, cf_found), 4),
        },
        "privacy_mia": {
            "membership_inference_auroc": round(mia_auroc, 4),
            "passes_privacy_gate_le_060": bool(mia_auroc <= 0.60),
        },
        "security_audit": {
            "critical_security_defects": len(defects),
            "defects": defects,
            "external_anchor_verified": anchor_ok,
            "external_anchor_head_seq": anchor["head_seq"],
        },
    }
