"""Integration & Governance tests for Phase 10 (API Gateway, Orchestrator, XAI, Fairness, RBAC)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from astraea.config import AstraeaConfig
from astraea.interfaces import AccessClassification
from backend.api.app import create_app
from backend.identity.auth import issue_signed_token, verify_signed_token
from governance.audit.external_anchor import create_external_anchor, verify_external_anchor
from governance.fairness.auditor import FairnessAuditor
from governance.privacy.pseudonymizer import PrivacyProtector
from governance.security.rbac import AccessControlEngine, Permission, Principal, Role
from models.explainability.explainer import CounterfactualExplainer, ShapleyExplainer


@pytest.mark.unit
def test_engine10_shapley_counterfactual_fairness_rbac_and_privacy() -> None:
    # Linear model f(x) = sigmoid(1.5*x0 - 1.0*x1 + 0.2*x2) for exact XAI verification
    def predict_fn(X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        logits = 1.5 * arr[:, 0] - 1.0 * arr[:, 1] + 0.2 * arr[:, 2]
        return 1.0 / (1.0 + np.exp(-logits))

    rng = np.random.default_rng(42)
    bg = rng.normal(0.0, 1.0, size=(120, 3))
    x_high = np.array([2.2, -1.5, 0.5])

    shap = ShapleyExplainer(predict_fn, bg, ["dti", "income", "age"], seed=42).explain(x_high, n_permutations=80)
    assert shap.efficiency_gap < 0.05
    assert shap.attributions["dti"] > 0.0
    assert shap.attributions["income"] > 0.0  # negative income x1=-1.5 increases risk relative to mean 0

    # Counterfactual must respect immutable feature 'age' (index 2)
    cf = CounterfactualExplainer(
        predict_fn, ["dti", "income", "age"], feature_stds=np.ones(3), immutable_indices={2}
    ).generate(x_high, target_max_score=0.25)
    assert cf.found is True
    assert cf.counterfactual_score <= 0.25
    assert "age" not in cf.feature_changes

    # Fairness auditor verifies equalized odds & 4/5ths rule
    y_true = rng.integers(0, 2, size=400)
    groups = np.array(["A"] * 200 + ["B"] * 200)
    y_prob = np.clip(0.15 + 0.70 * y_true + rng.normal(0, 0.08, 400), 0.01, 0.99)
    fair = FairnessAuditor().audit(y_true, y_prob, groups, attribute_name="segment")
    assert fair.passes_four_fifths_rule is True
    assert fair.passes_equalized_odds_10pct is True

    # RBAC + Tenant Isolation + Signed Token Auth
    rbac = AccessControlEngine()
    inv = Principal(user_id="inv_1", role=Role.INVESTIGATOR, tenant_id="bank_alpha")
    assert rbac.authorize(inv, Permission.DISPOSITION_CASE, resource_tenant="bank_alpha")[0] is True
    assert rbac.authorize(inv, Permission.APPROVE_MODEL, resource_tenant="bank_alpha")[0] is False
    assert rbac.authorize(inv, Permission.DISPOSITION_CASE, resource_tenant="bank_beta")[0] is False

    tok = issue_signed_token(inv)
    decoded = verify_signed_token(tok)
    assert decoded.user_id == "inv_1" and decoded.role == Role.INVESTIGATOR
    with pytest.raises(ValueError):
        verify_signed_token(tok + "tamper")

    # Privacy pseudonymization
    priv = PrivacyProtector(secret_salt="test-salt")
    rec = priv.minimize_record({"full_name": "Rohan Verma", "amount": 500.0}, allow_pii=False)
    assert rec["full_name"].startswith("psn_") and rec["full_name"] != "Rohan Verma"
    assert rec["amount"] == 500.0


@pytest.mark.integration
def test_phase10_fastapi_gateway_orchestrator_cases_and_rbac(tmp_path: Path) -> None:
    cfg = AstraeaConfig(workspace_root=tmp_path, runtime_dir=tmp_path / ".astraea")
    app = create_app(config=cfg)
    client = TestClient(app)

    # 1. Command Centre HTML & Health & Prometheus Metrics
    assert client.get("/").status_code == 200
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["audit_chain_intact"] is True

    # 1b. Security Remediation Verification: fail-closed auth & X-ASTRAEA-Role escalation rejected (401)
    assert client.get("/api/v1/overview").status_code == 401
    assert client.post("/api/v1/scenarios/macro-stress", json={}, headers={"X-ASTRAEA-Role": "risk_officer"}).status_code == 401
    assert client.get("/api/v1/overview", headers={"Authorization": "Bearer tampered.sig"}).status_code == 401

    ro_token = issue_signed_token(
        Principal(user_id="ro_dev", role=Role.RISK_OFFICER, clearance=AccessClassification.CONFIDENTIAL)
    )
    ro_headers = {"Authorization": f"Bearer {ro_token}"}

    # 2. Global overview & research catalog (authenticated)
    ov = client.get("/api/v1/overview", headers=ro_headers).json()
    assert ov["engines_active"] == 12 and ov["audit_chain_intact"] is True
    cat = client.get("/api/v1/research/catalog", headers=ro_headers).json()
    assert len(cat["hypotheses"]) == 5 and len(cat["experiment_arms"]) == 4

    # 3. RBAC enforcement: investigator role is forbidden from running macro stress scenarios (403)
    inv_token = issue_signed_token(
        Principal(user_id="inv_alice", role=Role.INVESTIGATOR, clearance=AccessClassification.CONFIDENTIAL)
    )
    r_forbidden = client.post(
        "/api/v1/scenarios/macro-stress",
        json={"rate_shock_bps": 200.0},
        headers={"Authorization": f"Bearer {inv_token}"},
    )
    assert r_forbidden.status_code == 403

    # 4. Multi-scale entity investigation opens a governed case -> investigator dispositions it
    brief = client.post(
        "/api/v1/investigate/entity",
        json={"entity_id": "corp_test_01", "exposure_ead": 200000.0, "fraud_score": 0.78},
        headers={"Authorization": f"Bearer {inv_token}"},
    ).json()
    assert brief["created_case_id"] is not None
    assert brief["governance_status"]["autonomous_freeze_policy_check"]["allowed"] is False

    case_id = brief["created_case_id"]
    disp = client.post(
        f"/api/v1/cases/{case_id}/disposition",
        json={"status": "closed_confirmed", "notes": "Verified by investigator"},
        headers={"Authorization": f"Bearer {inv_token}"},
    ).json()
    assert disp["status"] == "closed_confirmed"

    # 5. Live Network Graph, MILP Optimization, Macro Stress, Contagion, Digital Twin, Audit & Metrics
    net = client.get("/api/v1/network/graph", headers=ro_headers).json()
    assert len(net["d3_graph"]["nodes"]) > 0 and net["circular_flows_detected"] >= 1

    dec = client.post("/api/v1/decision/optimize", json={"budget": 250.0}, headers=ro_headers).json()
    assert dec["utility_gain_over_score_only"] > 0.0

    macro = client.post("/api/v1/scenarios/macro-stress", json={"n_obligors": 150, "rate_shock_bps": 200.0}, headers=ro_headers).json()
    assert macro["stressed_t_copula"]["es_99"] > macro["baseline_t_copula"]["es_99"]

    cont = client.post("/api/v1/scenarios/contagion", json={"shocked_liquid_assets_ratio": 0.15}, headers=ro_headers).json()
    assert len(cont["debtrank_ranking"]) == 8

    twin = client.post("/api/v1/scenarios/digital-twin", json={"n_steps": 8, "rate_hike_pct": 2.5}, headers=ro_headers).json()
    assert twin["counterfactual_comparison"]["replay_determinism_verified"] is True

    aud = client.get("/api/v1/audit/verify", headers=ro_headers).json()
    assert aud["intact"] is True and aud["event_count"] >= 3

    # 6. External cryptographic audit anchoring detects integrity and rejects tampering
    anchor_file = tmp_path / "external_anchor.json"
    create_external_anchor(app.state.orchestrator.audit, anchor_file, witness_key="unit-witness-key")
    ok_anc, errs_anc = verify_external_anchor(app.state.orchestrator.audit, anchor_file, witness_key="unit-witness-key")
    assert ok_anc is True and errs_anc == []
    ok_bad, _ = verify_external_anchor(app.state.orchestrator.audit, anchor_file, witness_key="wrong-key")
    assert ok_bad is False

    prom = client.get("/metrics").text
    assert "astraea_audit_chain_intact 1" in prom
