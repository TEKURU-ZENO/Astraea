"""Unit tests for continuous Phase 0 Governance: AuditLedger, PolicyEngine, and ModelRegistry."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pytest

from astraea.interfaces import EngineAssessment, RiskScale, UncertaintyEstimate
from astraea.reproducibility import capture_reproducibility_manifest
from governance.audit.ledger import AuditLedger
from governance.model_registry.registry import GovernanceViolationError, ModelRegistry
from governance.policy.engine import ModelStage, PolicyEngine
from research.benchmarks.ledger import BenchmarkEntry, SplitProtocolMetadata


def _make_benchmark(
    is_synthetic: bool = False,
    oot: bool = True,
    ece: float | None = 0.02,
) -> BenchmarkEntry:
    return BenchmarkEntry(
        engine_id="engine_03_credit_risk",
        model_name="cox_lgbm_v1",
        experiment_arm="MODEL_A",
        dataset_id="home_credit_stability" if not is_synthetic else "astraea_synth_v1",
        dataset_version="v1",
        is_synthetic=is_synthetic,
        primary_metric_name="roc_auc",
        primary_metric_value=0.81,
        calibration_ece=ece,
        calibration_brier=0.09 if ece is not None else None,
        split_protocol=SplitProtocolMetadata(out_of_time_verified=oot),
        leakage_check_passed=True,
        reproducibility=capture_reproducibility_manifest(seed=42, config={"v": 1}),
    )


@pytest.mark.unit
def test_audit_ledger_hash_chain_and_tamper_detection(tmp_path: Path) -> None:
    audit = AuditLedger(tmp_path / "audit.sqlite")
    audit.append("alice", "experiment.start", "run", "run_1", {"seed": 42})
    audit.append("alice", "model.register", "model", "mdl_1", {"stage": "experimental"})
    audit.append("bob", "model.approve", "model", "mdl_1", {"stage": "approved"})

    ok, errors = audit.verify_chain()
    assert ok is True
    assert errors == []

    # Simulate illicit tampering in SQLite
    with sqlite3.connect(audit.db_path) as conn:
        conn.execute("UPDATE audit_events SET actor = 'mallory' WHERE seq = 2")
        conn.commit()

    ok_after, errors_after = audit.verify_chain()
    assert ok_after is False
    assert any("Tampered payload" in e for e in errors_after)


@pytest.mark.unit
def test_model_registry_enforces_policy_gates_and_audits(tmp_path: Path) -> None:
    audit = AuditLedger(tmp_path / "audit.sqlite")
    registry = ModelRegistry(tmp_path / "registry.sqlite", audit_ledger=audit)

    model = registry.register(
        name="credit_pd_baseline",
        version="0.1.0",
        engine_id="engine_03_credit_risk",
        config_hash="a" * 64,
        actor="researcher_1",
    )
    assert model.stage == ModelStage.EXPERIMENTAL

    # Blocked: no benchmark attached
    with pytest.raises(GovernanceViolationError, match="POL-VAL-001"):
        registry.promote(model.model_id, ModelStage.VALIDATED, benchmark=None, actor="researcher_1")

    # Blocked: missing calibration diagnostics
    with pytest.raises(GovernanceViolationError, match="POL-VAL-004"):
        registry.promote(
            model.model_id,
            ModelStage.VALIDATED,
            benchmark=_make_benchmark(ece=None),
            actor="researcher_1",
        )

    # Blocked: synthetic-only benchmark cannot claim real-world validity
    with pytest.raises(GovernanceViolationError, match="POL-SYNTH-001"):
        registry.promote(
            model.model_id,
            ModelStage.VALIDATED,
            benchmark=_make_benchmark(is_synthetic=True),
            actor="researcher_1",
            claims_real_world_validity=True,
        )

    # Succeeds: valid OOT real-world calibrated benchmark -> VALIDATED
    valid_bench = _make_benchmark(is_synthetic=False, oot=True, ece=0.015)
    validated = registry.promote(
        model.model_id,
        ModelStage.VALIDATED,
        benchmark=valid_bench,
        actor="researcher_1",
        claims_real_world_validity=True,
    )
    assert validated.stage == ModelStage.VALIDATED

    # Blocked: APPROVED requires explicit human_approver
    with pytest.raises(GovernanceViolationError, match="POL-HITL-001"):
        registry.promote(
            model.model_id,
            ModelStage.APPROVED,
            benchmark=valid_bench,
            actor="researcher_1",
            human_approver=None,
        )

    # Succeeds with human_approver
    approved = registry.promote(
        model.model_id,
        ModelStage.APPROVED,
        benchmark=valid_bench,
        actor="researcher_1",
        human_approver="risk_committee_chair",
    )
    assert approved.stage == ModelStage.APPROVED
    assert approved.approved_by == "risk_committee_chair"

    # Full audit chain (including blocked attempts) must remain intact
    chain_ok, errors = audit.verify_chain()
    assert chain_ok is True
    assert errors == []
    assert audit.count() >= 6


@pytest.mark.unit
def test_policy_engine_enforces_prediction_vs_decision_separation() -> None:
    policy = PolicyEngine()
    assessment = EngineAssessment(
        engine_id="engine_01_fraud",
        scale=RiskScale.MICRO,
        entity_id="acct_001",
        as_of=datetime.now(timezone.utc),
        point_estimate=0.92,
        metric_name="fraud_probability",
        uncertainty=UncertaintyEstimate(epistemic=0.03, aleatoric=0.07, total=0.10),
    )

    # Autonomous consequential action without human review MUST be blocked
    blocked = policy.evaluate_operational_decision(
        assessment, proposed_action="account_freeze", human_reviewed=False
    )
    assert blocked.allowed is False
    assert blocked.rule_id == "POL-HITL-002"

    # Permitted after human review
    allowed = policy.evaluate_operational_decision(
        assessment, proposed_action="account_freeze", human_reviewed=True
    )
    assert allowed.allowed is True

    # Abstained assessment blocks consequential action even if attempted
    abstained_assessment = assessment.model_copy(
        update={
            "uncertainty": UncertaintyEstimate(
                epistemic=0.35,
                aleatoric=0.15,
                total=0.50,
                abstained=True,
                abstention_reason="High epistemic uncertainty / OOD shift",
            )
        }
    )
    abstained_decision = policy.evaluate_operational_decision(
        abstained_assessment, proposed_action="adverse_credit_decision", human_reviewed=True
    )
    assert abstained_decision.allowed is False
    assert abstained_decision.rule_id == "POL-UNC-001"
