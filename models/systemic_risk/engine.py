"""Engine 08 — Portfolio & Systemic Risk Intelligence Engine."""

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
from models.systemic_risk.contagion import DebtRankContagionModel, EisenbergNoeClearingEngine
from models.systemic_risk.portfolio_copula import CorrelatedPortfolioSimulator
from models.systemic_risk.stress_testing import PortfolioStressTester


class PortfolioSystemicRiskEngine:
    """Engine 08: Correlated portfolio risk, EVT tail quantification, reverse stress & contagion."""

    engine_id: str = "engine_08_systemic_risk"
    scale: RiskScale = RiskScale.MACRO

    def __init__(self, asset_correlation: float = 0.18, seed: int = 42) -> None:
        self.asset_correlation = asset_correlation
        self.seed = seed
        self.portfolio_sim = CorrelatedPortfolioSimulator(seed=seed)
        self.stress_tester = PortfolioStressTester(asset_correlation=asset_correlation, seed=seed)
        self.clearing = EisenbergNoeClearingEngine()
        self.debtrank = DebtRankContagionModel()

    def assess(
        self,
        entity_id: str,
        as_of: datetime,
        context: dict[str, Any],
    ) -> EngineAssessment:
        """Assess systemic / portfolio tail risk against available capital buffer."""
        pds = np.asarray(context["pds"], dtype=np.float64)
        lgds = np.asarray(context["lgds"], dtype=np.float64)
        eads = np.asarray(context["eads"], dtype=np.float64)
        capital = float(context.get("capital_buffer", np.sum(eads) * 0.12))
        n_sims = int(context.get("n_simulations", 5_000))

        t_dist, _ = self.portfolio_sim.simulate(
            pds, lgds, eads, copula="t", asset_correlation=self.asset_correlation, n_simulations=n_sims
        )
        g_dist, _ = self.portfolio_sim.simulate(
            pds, lgds, eads, copula="gaussian", asset_correlation=self.asset_correlation, n_simulations=n_sims
        )

        # Model epistemic uncertainty = discrepancy between heavy-tailed t-copula and Gaussian copula ES
        es_ratio = t_dist.es_99 / max(1.0, capital)
        copula_gap = abs(t_dist.es_99 - g_dist.es_99) / max(1.0, capital)

        rec = (
            DecisionRecommendation.PRIORITIZE_INVESTIGATION
            if es_ratio >= 0.85
            else DecisionRecommendation.MONITOR
        )
        return EngineAssessment(
            engine_id=self.engine_id,
            scale=self.scale,
            entity_id=entity_id,
            as_of=as_of,
            point_estimate=round(es_ratio, 4),
            metric_name="es99_to_capital_ratio",
            uncertainty=UncertaintyEstimate(
                epistemic=round(copula_gap, 4),
                aleatoric=round(t_dist.loss_std / max(1.0, capital), 4),
                total=round(float(np.sqrt(copula_gap**2 + (t_dist.loss_std / max(1.0, capital)) ** 2)), 4),
            ),
            recommendation=rec,
            evidence={
                "t_copula_summary": t_dist.model_dump(),
                "gaussian_copula_summary": g_dist.model_dump(),
                "capital_buffer": round(capital, 2),
                "tail_multiplier_t_vs_gaussian": round(t_dist.es_999 / max(1.0, g_dist.es_999), 3),
            },
            assumptions=[
                "Student-t copula (df=5) captures tail default clustering absent from Gaussian copula",
                "Downturn LGD co-moves negatively with latent systematic macro factor",
            ],
            requires_human_review=True,
        )
