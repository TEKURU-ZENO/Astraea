"""Engine 07 — Bayesian Financial Decision Intelligence (Shared Probabilistic Layer)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np

from astraea.interfaces import EngineAssessment, RiskScale, UncertaintyEstimate
from models.bayesian.conformal import (
    AdaptiveConformalInference,
    ConformalEvaluationReport,
    SplitConformalBinaryClassifier,
)
from models.bayesian.models import (
    DeepEnsembleClassifier,
    GaussianProcessRiskModel,
    MCDropoutClassifier,
    VariationalBNNClassifier,
)
from models.bayesian.selective import (
    RiskCoverageReport,
    compute_risk_coverage,
    route_selective_decision,
)


class BayesianDecisionIntelligenceEngine:
    """Engine 07: Shared uncertainty quantification, conformal calibration, and selective abstention."""

    engine_id: str = "engine_07_bayesian"
    scale: RiskScale = RiskScale.MICRO

    def __init__(self, alpha: float = 0.10, seed: int = 42) -> None:
        self.alpha = alpha
        self.seed = seed
        self.ensemble = DeepEnsembleClassifier(n_members=5, seed=seed)
        self.bnn = VariationalBNNClassifier(seed=seed)
        self.mc_dropout = MCDropoutClassifier(seed=seed)
        self.gp = GaussianProcessRiskModel(seed=seed)
        self.conformal = SplitConformalBinaryClassifier(alpha=alpha)
        self.aci = AdaptiveConformalInference(alpha_target=alpha, gamma=0.02)
        self._fitted = False

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_cal: np.ndarray,
        y_cal: np.ndarray,
    ) -> BayesianDecisionIntelligenceEngine:
        self.ensemble.fit(X_train, y_train, X_cal=X_cal, y_cal=y_cal)
        self.bnn.fit(X_train, y_train)
        self.mc_dropout.fit(X_train, y_train)
        cal_out = self.ensemble.predict_decomposed(X_cal)
        self.conformal.calibrate(y_cal, cal_out["mean_prob"])
        self._fitted = True
        return self

    def predict_with_uncertainty(self, X: np.ndarray) -> dict[str, np.ndarray]:
        if not self._fitted:
            raise RuntimeError("BayesianDecisionIntelligenceEngine must be fitted first.")
        ens = self.ensemble.predict_decomposed(X)
        bnn = self.bnn.predict_decomposed(X)
        mc = self.mc_dropout.predict_decomposed(X)

        mean_prob = np.clip(
            0.55 * ens["mean_prob"] + 0.25 * bnn["mean_prob"] + 0.20 * mc["mean_prob"],
            1e-6,
            1.0 - 1e-6,
        )
        # Combine intra-model epistemic std with cross-family disagreement
        cross_std = np.std(
            np.vstack([ens["mean_prob"], bnn["mean_prob"], mc["mean_prob"]]), axis=0
        )
        epistemic_std = np.sqrt(ens["epistemic_std"] ** 2 + cross_std**2)
        aleatoric_std = ens["aleatoric_std"]
        sets, sizes = self.conformal.predict_sets(mean_prob)
        return {
            "mean_prob": mean_prob,
            "epistemic_std": epistemic_std,
            "aleatoric_std": aleatoric_std,
            "bald_mi": ens["bald_mi"],
            "conformal_set_sizes": sizes,
            "conformal_sets": sets,
            "bnn_prob": bnn["mean_prob"],
            "mc_dropout_prob": mc["mean_prob"],
            "ensemble_prob": ens["mean_prob"],
        }

    def evaluate_selective(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        threshold: float = 0.5,
    ) -> tuple[ConformalEvaluationReport, RiskCoverageReport]:
        out = self.predict_with_uncertainty(X_test)
        conf_rep = self.conformal.evaluate(y_test, out["mean_prob"])
        # Rank confidence by total predictive uncertainty (epistemic + aleatoric)
        total_unc = np.sqrt(out["epistemic_std"] ** 2 + out["aleatoric_std"] ** 2)
        rc_rep = compute_risk_coverage(y_test, out["mean_prob"], total_unc, threshold=threshold)
        return conf_rep, rc_rep

    def assess(
        self,
        entity_id: str,
        as_of: datetime,
        context: dict[str, Any],
    ) -> EngineAssessment:
        x_row = np.asarray(context["x_row"], dtype=np.float64).reshape(1, -1)
        ood_flag = bool(context.get("ood_shift_flag", False))
        out = self.predict_with_uncertainty(x_row)
        p = float(out["mean_prob"][0])
        epi = float(out["epistemic_std"][0])
        alea = float(out["aleatoric_std"][0])
        tot = float(np.sqrt(epi**2 + alea**2))
        c_size = int(out["conformal_set_sizes"][0])

        rec, abstained, reason = route_selective_decision(
            prob=p,
            epistemic_std=epi,
            conformal_set_size=c_size,
            ood_shift_flag=ood_flag,
        )
        return EngineAssessment(
            engine_id=self.engine_id,
            scale=self.scale,
            entity_id=entity_id,
            as_of=as_of,
            point_estimate=p,
            metric_name="bayesian_calibrated_risk_probability",
            uncertainty=UncertaintyEstimate(
                epistemic=round(epi, 5),
                aleatoric=round(alea, 5),
                total=round(tot, 5),
                conformal_coverage_level=1.0 - self.alpha,
                distribution_shift_flag=ood_flag,
                abstained=abstained,
                abstention_reason=reason,
            ),
            recommendation=rec,
            evidence={
                "conformal_set_size": c_size,
                "bald_mutual_info": round(float(out["bald_mi"][0]), 5),
                "ensemble_prob": round(float(out["ensemble_prob"][0]), 5),
                "bnn_prob": round(float(out["bnn_prob"][0]), 5),
                "mc_dropout_prob": round(float(out["mc_dropout_prob"][0]), 5),
                "temperature": round(self.ensemble.temperature, 4),
            },
            assumptions=[
                "Split conformal guarantee holds under exchangeability; use ACI under temporal drift",
                "Epistemic uncertainty captures parameter/model disagreement across BNN, MC Dropout & Deep Ensemble",
            ],
            requires_human_review=True,
        )
