"""Policy & Permission Gate enforcing scientific validation and human-in-the-loop governance."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel

from astraea.interfaces import EngineAssessment
from research.benchmarks.ledger import BenchmarkEntry


class ModelStage(str, Enum):
    """Governed lifecycle stages for all ASTRAEA models."""

    EXPERIMENTAL = "experimental"
    VALIDATED = "validated"
    APPROVED = "approved"
    DEPRECATED = "deprecated"


CONSEQUENTIAL_ACTIONS = {
    "adverse_credit_decision",
    "credit_limit_reduction",
    "account_freeze",
    "sar_filing_escalation",
    "fraud_enforcement_block",
}


class PolicyDecision(BaseModel):
    """Structured output of a governance policy check."""

    allowed: bool
    rule_id: str
    reason: str


class PolicyEngine:
    """Evaluates scientific promotion gates and operational decision safeguards."""

    def evaluate_model_promotion(
        self,
        target_stage: ModelStage,
        benchmark: BenchmarkEntry | None,
        human_approver: str | None = None,
        claims_real_world_validity: bool = False,
    ) -> PolicyDecision:
        """Gate lifecycle promotion of any model in the registry."""
        if target_stage in (ModelStage.EXPERIMENTAL, ModelStage.DEPRECATED):
            return PolicyDecision(
                allowed=True,
                rule_id="POL-STAGE-001",
                reason=f"Transition to {target_stage.value} permitted.",
            )

        if benchmark is None:
            return PolicyDecision(
                allowed=False,
                rule_id="POL-VAL-001",
                reason=f"Cannot promote to {target_stage.value} without an attached BenchmarkEntry.",
            )

        if not benchmark.leakage_check_passed:
            return PolicyDecision(
                allowed=False,
                rule_id="POL-VAL-002",
                reason="BenchmarkEntry did not pass anti-leakage verification.",
            )

        if not benchmark.split_protocol.out_of_time_verified:
            return PolicyDecision(
                allowed=False,
                rule_id="POL-VAL-003",
                reason="Chronological out-of-time (OOT) verification is mandatory for promotion.",
            )

        if benchmark.calibration_ece is None and benchmark.calibration_brier is None:
            return PolicyDecision(
                allowed=False,
                rule_id="POL-VAL-004",
                reason="Calibration diagnostics (ECE or Brier score) are required before promotion.",
            )

        if claims_real_world_validity and benchmark.is_synthetic:
            return PolicyDecision(
                allowed=False,
                rule_id="POL-SYNTH-001",
                reason="Synthetic-only benchmark evidence cannot support a real-world validity claim.",
            )

        if target_stage == ModelStage.APPROVED:
            if not human_approver or not human_approver.strip():
                return PolicyDecision(
                    allowed=False,
                    rule_id="POL-HITL-001",
                    reason="Promotion to APPROVED requires explicit human_approver sign-off.",
                )

        return PolicyDecision(
            allowed=True,
            rule_id="POL-PASS",
            reason=f"All scientific and governance criteria satisfied for {target_stage.value}.",
        )

    def evaluate_operational_decision(
        self,
        assessment: EngineAssessment,
        proposed_action: str,
        human_reviewed: bool,
    ) -> PolicyDecision:
        """Enforce explicit separation between prediction and consequential financial action."""
        if assessment.uncertainty.abstained and proposed_action in CONSEQUENTIAL_ACTIONS:
            return PolicyDecision(
                allowed=False,
                rule_id="POL-UNC-001",
                reason="Model abstained due to uncertainty/insufficient evidence; consequential action blocked.",
            )

        if proposed_action in CONSEQUENTIAL_ACTIONS and not human_reviewed:
            return PolicyDecision(
                allowed=False,
                rule_id="POL-HITL-002",
                reason=(
                    f"Action '{proposed_action}' is consequential and cannot execute autonomously "
                    "without explicit human investigator/risk-officer review."
                ),
            )

        return PolicyDecision(
            allowed=True,
            rule_id="POL-DEC-PASS",
            reason=f"Action '{proposed_action}' permitted under governance controls.",
        )
