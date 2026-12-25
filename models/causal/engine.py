"""Engine 05 — Causal Financial Intelligence Engine (Causal Credit Deterioration Attribution)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
from pydantic import BaseModel

from astraea.interfaces import (
    DecisionRecommendation,
    EngineAssessment,
    RiskScale,
    UncertaintyEstimate,
)
from models.causal.discovery import DiscoveredCausalGraph, PCStyleCausalDiscovery
from models.causal.estimators import (
    CausalEstimateReport,
    DifferenceInDifferencesEstimator,
    DoubleMLEstimator,
    InstrumentalVariables2SLS,
)
from models.causal.scm import StructuralCausalModel, build_credit_deterioration_scm


class CreditDeteriorationDecomposition(BaseModel):
    """Separates borrower-specific deterioration from external macroeconomic shock effects."""

    borrower_idiosyncratic_effect: CausalEstimateReport
    macro_external_effect: CausalEstimateReport
    estimated_macro_share: float
    estimated_borrower_share: float
    dominant_driver: str


class CausalFinancialIntelligenceEngine:
    """Engine 05: Causal attribution, counterfactual reasoning, and identification-audited inference."""

    engine_id: str = "engine_05_causal"
    scale: RiskScale = RiskScale.MACRO

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.dml = DoubleMLEstimator(n_splits=5, nuisance_learner="gbdt", seed=seed)
        self.iv_2sls = InstrumentalVariables2SLS()
        self.did = DifferenceInDifferencesEstimator()
        self.discovery = PCStyleCausalDiscovery(alpha=0.01, max_cond_size=2)
        self.credit_scm: StructuralCausalModel = build_credit_deterioration_scm()

    def decompose_credit_deterioration(
        self,
        borrower_treatment: np.ndarray,
        macro_treatment: np.ndarray,
        confounders: np.ndarray,
        credit_outcome: np.ndarray,
        borrower_treatment_name: str = "borrower_leverage_or_utilization",
        macro_treatment_name: str = "macro_rate_or_unemp_shock",
        outcome_name: str = "credit_deterioration",
    ) -> CreditDeteriorationDecomposition:
        """Estimate borrower-specific vs external macro causal effects via cross-fitted Double ML."""
        X_base = np.asarray(confounders, dtype=np.float64)
        if X_base.ndim == 1:
            X_base = X_base[:, None]
        b_arr = np.asarray(borrower_treatment, dtype=np.float64)
        m_arr = np.asarray(macro_treatment, dtype=np.float64)
        y_arr = np.asarray(credit_outcome, dtype=np.float64)

        # Standardize treatments for apples-to-apples 1-SD effect share decomposition
        b_std = (b_arr - np.mean(b_arr)) / (np.std(b_arr) + 1e-8)
        m_std = (m_arr - np.mean(m_arr)) / (np.std(m_arr) + 1e-8)

        # Borrower causal effect controlling for confounders + macro
        X_for_borrower = np.column_stack([X_base, m_std])
        b_rep = self.dml.estimate(
            X=X_for_borrower,
            treatment=b_std,
            outcome=y_arr,
            treatment_name=borrower_treatment_name,
            outcome_name=outcome_name,
        )

        # External macro causal effect controlling for confounders
        m_rep = self.dml.estimate(
            X=X_base,
            treatment=m_std,
            outcome=y_arr,
            treatment_name=macro_treatment_name,
            outcome_name=outcome_name,
        )

        abs_b = abs(b_rep.estimate)
        abs_m = abs(m_rep.estimate)
        denom = max(1e-12, abs_b + abs_m)
        b_share = abs_b / denom
        m_share = abs_m / denom
        dominant = (
            macro_treatment_name if m_share > b_share else borrower_treatment_name
        )

        return CreditDeteriorationDecomposition(
            borrower_idiosyncratic_effect=b_rep,
            macro_external_effect=m_rep,
            estimated_macro_share=round(float(m_share), 4),
            estimated_borrower_share=round(float(b_share), 4),
            dominant_driver=dominant,
        )

    def discover_causal_structure(
        self,
        data: np.ndarray,
        variable_names: list[str],
    ) -> DiscoveredCausalGraph:
        return self.discovery.discover(data, variable_names)

    def assess(
        self,
        entity_id: str,
        as_of: datetime,
        context: dict[str, Any],
    ) -> EngineAssessment:
        """Emit governed causal EngineAssessment with mandatory identification disclosures."""
        rep: CausalEstimateReport = context["causal_report"]
        abstained = (not rep.refutation_passed) or bool(rep.warnings)
        return EngineAssessment(
            engine_id=self.engine_id,
            scale=self.scale,
            entity_id=entity_id,
            as_of=as_of,
            point_estimate=rep.estimate,
            metric_name=f"causal_effect_{rep.treatment_name}_on_{rep.outcome_name}",
            uncertainty=UncertaintyEstimate(
                epistemic=round(rep.se, 5),
                aleatoric=0.0,
                total=round(rep.se, 5),
                confidence_interval=(round(rep.ci_lower_95, 5), round(rep.ci_upper_95, 5)),
                abstained=abstained,
                abstention_reason="; ".join(rep.warnings) if abstained else None,
            ),
            recommendation=(
                DecisionRecommendation.ABSTAIN_INSUFFICIENT_EVIDENCE
                if abstained
                else DecisionRecommendation.HUMAN_REVIEW_REQUIRED
            ),
            evidence=rep.model_dump(),
            assumptions=rep.identification_assumptions,
            requires_human_review=True,
            governance_notice=(
                "Observational causal estimate conditional on stated DAG & identification assumptions; "
                "requires domain scientist review."
            ),
        )
