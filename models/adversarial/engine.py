"""Engine 06 — Adversarial Financial AI & Reliability Monitoring Engine."""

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
from models.adversarial.drift_and_ood import ConceptDriftMonitor, MahalanobisOODDetector
from models.adversarial.robust_learning import CVaRDROClassifier, DataPoisoningDetector
from models.adversarial.simulator import AdversarialFinancialSimulator, EvasionResilienceTester


class AdversarialResilienceEngine:
    """Engine 06: DRO robust modeling, OOD & concept-drift defense, poisoning scans, and red-teaming."""

    engine_id: str = "engine_06_adversarial"
    scale: RiskScale = RiskScale.MESO

    def __init__(self, alpha_cvar: float = 0.35, seed: int = 42) -> None:
        self.seed = seed
        self.dro_model = CVaRDROClassifier(alpha_cvar=alpha_cvar, seed=seed)
        self.ood = MahalanobisOODDetector()
        self.drift = ConceptDriftMonitor()
        self.poison = DataPoisoningDetector(seed=seed)
        self.evasion = EvasionResilienceTester()
        self.simulator = AdversarialFinancialSimulator(seed=seed)
        self._fitted = False

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        group_ids: np.ndarray | None = None,
    ) -> AdversarialResilienceEngine:
        self.ood.fit(X_train)
        self.dro_model.fit(X_train, y_train, group_ids=group_ids)
        self._fitted = True
        return self

    def assess(
        self,
        entity_id: str,
        as_of: datetime,
        context: dict[str, Any],
    ) -> EngineAssessment:
        if not self._fitted:
            raise RuntimeError("AdversarialResilienceEngine must be fitted before assess.")
        x_row = np.asarray(context["x_row"], dtype=np.float64).reshape(1, -1)
        prob = float(self.dro_model.predict_proba(x_row)[0])
        ood_dist = float(self.ood.score(x_row)[0])
        ood_flag = bool(ood_dist > self.ood.distance_threshold)

        rec = (
            DecisionRecommendation.FLAG_DISTRIBUTION_SHIFT
            if ood_flag
            else (
                DecisionRecommendation.PRIORITIZE_INVESTIGATION
                if prob >= 0.5
                else DecisionRecommendation.MONITOR
            )
        )
        return EngineAssessment(
            engine_id=self.engine_id,
            scale=self.scale,
            entity_id=entity_id,
            as_of=as_of,
            point_estimate=prob,
            metric_name="dro_robust_risk_probability",
            uncertainty=UncertaintyEstimate(
                epistemic=round(min(1.0, ood_dist / max(1.0, self.ood.distance_threshold * 2.0)), 4),
                aleatoric=round(float(np.sqrt(max(0.0, prob * (1.0 - prob)))), 4),
                total=round(min(1.0, ood_dist / max(1.0, self.ood.distance_threshold * 2.0)), 4),
                distribution_shift_flag=ood_flag,
                abstained=ood_flag,
                abstention_reason=(
                    f"Mahalanobis OOD distance {ood_dist:.2f} > threshold {self.ood.distance_threshold:.2f}"
                    if ood_flag
                    else None
                ),
            ),
            recommendation=rec,
            evidence={
                "mahalanobis_distance": round(ood_dist, 4),
                "ood_threshold": round(self.ood.distance_threshold, 4),
                "dro_alpha_cvar": self.dro_model.alpha_cvar,
            },
            assumptions=[
                "Mahalanobis OOD assumes regularized Gaussian feature geometry in standardized space",
                "CVaR-DRO optimizes worst-alpha empirical tail risk",
            ],
            requires_human_review=True,
        )
