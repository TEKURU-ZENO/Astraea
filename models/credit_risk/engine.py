"""Engine 03 — Unified Quantitative Credit Risk Intelligence Engine."""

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
from models.credit_risk.lgd_ead_ecl import ECLOutput, IFRS9ECLCalculator
from models.credit_risk.metrics import CreditEvaluationReport, evaluate_credit_pd
from models.credit_risk.pd_models import (
    LogisticCreditPDModel,
    NeuralAdditiveCreditModel,
    PitTtcConverter,
    ProbitCreditPDModel,
    XGBoostCreditPDModel,
)


class DynamicEarlyWarningSignal(BaseModel):
    deterioration_score: float
    flags: list[str]
    utilization_trend: float
    delinquency_acceleration: float


class CreditRiskIntelligenceEngine:
    """Engine 03: Multi-model calibrated PD, PIT/TTC separation, IFRS 9 ECL, and Early Warning."""

    engine_id: str = "engine_03_credit_risk"
    scale: RiskScale = RiskScale.MICRO

    def __init__(self, asset_correlation: float = 0.15, seed: int = 42) -> None:
        self.seed = seed
        self.logistic = LogisticCreditPDModel(seed=seed)
        self.probit = ProbitCreditPDModel()
        self.xgb = XGBoostCreditPDModel(seed=seed)
        self.nam = NeuralAdditiveCreditModel(seed=seed)
        self.pit_ttc = PitTtcConverter(asset_correlation=asset_correlation)
        self.ecl_calc = IFRS9ECLCalculator()
        self._fitted = False

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> CreditRiskIntelligenceEngine:
        self.logistic.fit(X_train, y_train)
        self.probit.fit(X_train, y_train)
        self.xgb.fit(X_train, y_train, X_cal=X_val, y_cal=y_val)
        self.nam.fit(X_train, y_train)
        self._fitted = True
        return self

    def predict_pd_batch(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        if not self._fitted:
            raise RuntimeError("CreditRiskIntelligenceEngine must be fitted before prediction.")
        p_log = self.logistic.predict_proba(X)
        p_prob = self.probit.predict_proba(X)
        p_xgb = self.xgb.predict_proba(X)
        p_nam = self.nam.predict_proba(X)

        stack = np.vstack([p_log, p_prob, p_xgb, p_nam])
        ens = np.clip(0.15 * p_log + 0.15 * p_prob + 0.45 * p_xgb + 0.25 * p_nam, 1e-6, 1.0 - 1e-6)
        epistemic = np.std(stack, axis=0)
        return ens, epistemic, {
            "credit_logistic_l2": p_log,
            "credit_probit": p_prob,
            "credit_xgboost_calibrated": p_xgb,
            "credit_neural_additive_model": p_nam,
        }

    def evaluate_all_pd_models(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        n_bootstrap: int = 200,
    ) -> dict[str, CreditEvaluationReport]:
        ens, _, comps = self.predict_pd_batch(X_test)
        all_preds = {**comps, "engine_03_pd_ensemble": ens}
        return {
            name: evaluate_credit_pd(name, y_test, preds, n_bootstrap=n_bootstrap, seed=self.seed)
            for name, preds in all_preds.items()
        }

    @staticmethod
    def evaluate_early_warning(
        recent_delinquencies: list[int],
        recent_utilizations: list[float],
        macro_stress_z: float = 0.0,
        distressed_counterparties: int = 0,
    ) -> DynamicEarlyWarningSignal:
        """Continuously detect dynamic borrower deterioration prior to 90-DPD default."""
        flags: list[str] = []
        delinq_acc = (
            float(recent_delinquencies[-1] - recent_delinquencies[0])
            if len(recent_delinquencies) >= 2
            else 0.0
        )
        util_trend = (
            float(recent_utilizations[-1] - recent_utilizations[0])
            if len(recent_utilizations) >= 2
            else 0.0
        )

        score = 0.0
        if delinq_acc >= 1.0:
            score += 0.35
            flags.append(f"delinquency_acceleration:+{delinq_acc:.0f}_buckets")
        if recent_delinquencies and recent_delinquencies[-1] >= 2:
            score += 0.25
            flags.append(f"active_delinquency_bucket:{recent_delinquencies[-1]}")
        if util_trend >= 0.15:
            score += 0.20
            flags.append(f"credit_utilization_surge:+{util_trend:.2f}")
        if macro_stress_z <= -1.0:
            score += 0.15
            flags.append(f"adverse_macro_regime:z={macro_stress_z:.2f}")
        if distressed_counterparties > 0:
            score += min(0.25, 0.10 * distressed_counterparties)
            flags.append(f"distressed_counterparties:{distressed_counterparties}")

        return DynamicEarlyWarningSignal(
            deterioration_score=round(min(1.0, score), 4),
            flags=flags,
            utilization_trend=round(util_trend, 4),
            delinquency_acceleration=round(delinq_acc, 4),
        )

    def assess(
        self,
        entity_id: str,
        as_of: datetime,
        context: dict[str, Any],
    ) -> EngineAssessment:
        """Emit governed EngineAssessment with PIT/TTC PD, IFRS 9 ECL, NAM explanation & early warning."""
        x_row = np.asarray(context["x_row"], dtype=np.float64).reshape(1, -1)
        macro_z = float(context.get("macro_z", 0.0))
        lgd = float(context.get("lgd", 0.45))
        ead = float(context.get("ead", 10_000.0))
        pd_orig = float(context.get("pd_origination", 0.05))
        dpd = int(context.get("days_past_due", 0))
        feature_names = context.get("feature_names", [f"f{i}" for i in range(x_row.shape[1])])

        ens, epi, comps = self.predict_pd_batch(x_row)
        pd_ttc = float(ens[0])
        pd_pit = float(self.pit_ttc.ttc_to_pit(pd_ttc, macro_z=macro_z))
        ep = float(epi[0])
        al = float(np.sqrt(max(0.0, pd_pit * (1.0 - pd_pit))))
        tot = float(np.sqrt(ep**2 + al**2))

        ecl: ECLOutput = self.ecl_calc.compute_ecl(
            pd_pit_annual=pd_pit,
            pd_origination=pd_orig,
            lgd=lgd,
            ead=ead,
            days_past_due=dpd,
            pd_ttc_annual=pd_ttc,
        )

        nam_contribs = self.nam.explain_contributions(x_row)[0]
        top_idx = np.argsort(-np.abs(nam_contribs))[:5]
        nam_top = {str(feature_names[j]): round(float(nam_contribs[j]), 4) for j in top_idx}

        abstained = ep >= 0.18
        if abstained:
            rec = DecisionRecommendation.ABSTAIN_INSUFFICIENT_EVIDENCE
        elif ecl.ifrs9_stage >= 2 or pd_pit >= 0.25:
            rec = DecisionRecommendation.HUMAN_REVIEW_REQUIRED
        else:
            rec = DecisionRecommendation.MONITOR

        return EngineAssessment(
            engine_id=self.engine_id,
            scale=self.scale,
            entity_id=entity_id,
            as_of=as_of,
            point_estimate=pd_pit,
            metric_name="pit_probability_of_default",
            uncertainty=UncertaintyEstimate(
                epistemic=ep,
                aleatoric=al,
                total=tot,
                abstained=abstained,
                abstention_reason=f"High credit model disagreement ({ep:.3f})" if abstained else None,
            ),
            recommendation=rec,
            evidence={
                "pd_pit": round(pd_pit, 5),
                "pd_ttc": round(pd_ttc, 5),
                "macro_z": macro_z,
                "ifrs9_ecl": ecl.model_dump(),
                "component_pds": {k: round(float(v[0]), 5) for k, v in comps.items()},
                "nam_top_feature_contributions": nam_top,
            },
            assumptions=[
                "Explicit separation of Point-in-Time (PIT) vs Through-the-Cycle (TTC) PD",
                "Explicit separation of IFRS 9 accounting ECL vs Basel III IRB regulatory capital",
            ],
            requires_human_review=True,
        )
