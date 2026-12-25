"""Engine 09 — Intelligent Investigation & Decision Optimization Engine."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np

from astraea.interfaces import (
    DecisionRecommendation,
    EngineAssessment,
    RiskScale,
    UncertaintyEstimate,
)
from models.decision.bandits_and_active import (
    ActiveLearningQuerySelector,
    LinUCBInvestigationBandit,
    PrimalDualConstrainedRLPolicy,
)
from models.decision.optimizer import (
    InvestigationCandidate,
    MILPInvestigationOptimizer,
    OptimizationResult,
    greedy_score_baseline,
)


class DecisionOptimizationEngine:
    """Engine 09: Converts calibrated multi-engine risks into optimal human investigation queues."""

    engine_id: str = "engine_09_decision"
    scale: RiskScale = RiskScale.MESO

    def __init__(
        self,
        uncertainty_penalty_lambda: float = 50.0,
        urgency_weight: float = 0.15,
    ) -> None:
        self.optimizer = MILPInvestigationOptimizer(
            uncertainty_penalty_lambda=uncertainty_penalty_lambda,
            urgency_weight=urgency_weight,
        )
        self.bandit = LinUCBInvestigationBandit(context_dim=6, alpha_ucb=0.4)
        self.active_learner = ActiveLearningQuerySelector()

    def prioritize_queue(
        self,
        candidates: list[InvestigationCandidate],
        budget: float,
        queue_capacities: dict[str, int] | None = None,
        max_expected_fps: float | None = None,
    ) -> OptimizationResult:
        return self.optimizer.optimize(
            candidates,
            budget=budget,
            queue_capacities=queue_capacities,
            max_expected_fps=max_expected_fps,
        )

    def compare_against_score_baseline(
        self,
        candidates: list[InvestigationCandidate],
        budget: float,
    ) -> tuple[OptimizationResult, OptimizationResult]:
        opt = self.optimizer.optimize(candidates, budget=budget)
        base = greedy_score_baseline(candidates, budget=budget)
        return opt, base

    @staticmethod
    def build_bandit_contexts(candidates: list[InvestigationCandidate]) -> np.ndarray:
        rows = [
            [
                1.0,
                c.risk_probability,
                float(np.log1p(c.expected_loss_exposure)),
                c.epistemic_uncertainty,
                c.urgency,
                c.evidence_quality,
            ]
            for c in candidates
        ]
        return np.asarray(rows, dtype=np.float64)

    def assess(
        self,
        entity_id: str,
        as_of: datetime,
        context: dict[str, Any],
    ) -> EngineAssessment:
        candidates: list[InvestigationCandidate] = context["candidates"]
        budget = float(context["budget"])
        opt, base = self.compare_against_score_baseline(candidates, budget=budget)

        utility_lift = opt.expected_net_utility - base.expected_net_utility
        return EngineAssessment(
            engine_id=self.engine_id,
            scale=self.scale,
            entity_id=entity_id,
            as_of=as_of,
            point_estimate=opt.expected_net_utility,
            metric_name="portfolio_expected_investigation_utility",
            uncertainty=UncertaintyEstimate(
                epistemic=round(
                    float(
                        np.mean([candidates[i].epistemic_uncertainty for i in opt.selected_indices])
                        if opt.selected_indices
                        else 0.0
                    ),
                    4,
                ),
                aleatoric=round(opt.expected_false_positives / max(1, opt.n_selected), 4),
                total=round(opt.expected_false_positives / max(1, opt.n_selected), 4),
            ),
            recommendation=(
                DecisionRecommendation.PRIORITIZE_INVESTIGATION
                if opt.n_selected > 0
                else DecisionRecommendation.MONITOR
            ),
            evidence={
                "milp_result": opt.model_dump(),
                "score_baseline_result": base.model_dump(),
                "utility_gain_over_score_only": round(utility_lift, 2),
            },
            assumptions=[
                "Expected utility assumes calibrated posterior risk probabilities from upstream engines",
                "Human investigator reviews and dispositions every selected case",
            ],
            requires_human_review=True,
        )
