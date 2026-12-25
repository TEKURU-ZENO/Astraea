"""Engine 01 — Multi-Model Financial Fraud Intelligence Engine with Uncertainty & Evidence."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Sequence

import numpy as np
from pydantic import BaseModel

from astraea.interfaces import (
    DecisionRecommendation,
    EngineAssessment,
    RiskScale,
    UncertaintyEstimate,
)
from data.ingestion.feature_store import FEATURE_NAMES, FeatureMatrix
from models.fraud.anomaly import IsolationFraudDetector, VAEFraudDetector
from models.fraud.metrics import (
    FraudEvaluationReport,
    evaluate_fraud_predictions,
    optimize_cost_threshold,
)
from models.fraud.sequence import TemporalConvFraudModel, build_causal_account_sequences
from models.fraud.supervised import HistGBDTFraudModel, LogisticFraudBaseline, XGBoostFraudModel


class FraudComponentScores(BaseModel):
    xgboost_prob: float
    hist_gbdt_prob: float
    sequence_tcn_prob: float
    isolation_anomaly: float
    vae_zeroday_anomaly: float
    ensemble_prob: float
    epistemic_uncertainty: float
    aleatoric_uncertainty: float


class FraudIntelligenceEngine:
    """Engine 01: Multi-model fraud detection & zero-day discovery with calibrated uncertainty.

    Combines supervised tabular learners (XGBoost, HistGBDT), a causal sequence TCN, and
    unsupervised zero-day anomaly detectors (IsolationForest, VAE). Quantifies epistemic
    uncertainty from model disagreement and abstains when evidence is ambiguous or shifted.
    """

    engine_id: str = "engine_01_fraud"
    scale: RiskScale = RiskScale.MICRO

    def __init__(
        self,
        seq_len: int = 6,
        epistemic_abstention_threshold: float = 0.22,
        seed: int = 42,
    ) -> None:
        self.seq_len = seq_len
        self.epistemic_abstention_threshold = epistemic_abstention_threshold
        self.seed = seed

        self.xgb_model = XGBoostFraudModel(seed=seed)
        self.gbdt_model = HistGBDTFraudModel(seed=seed)
        self.logistic_baseline = LogisticFraudBaseline(seed=seed)
        self.seq_model = TemporalConvFraudModel(seq_len=seq_len, seed=seed)
        self.iso_detector = IsolationFraudDetector(seed=seed)
        self.vae_detector = VAEFraudDetector(seed=seed)

        self._feature_mean: np.ndarray | None = None
        self._feature_std: np.ndarray | None = None
        self.decision_threshold: float = 0.5
        self._fitted: bool = False

    def fit(
        self,
        fm: FeatureMatrix,
        train_idx: np.ndarray,
        val_idx: np.ndarray,
        fp_investigation_cost: float = 25.0,
    ) -> FraudIntelligenceEngine:
        X_train, y_train = fm.X[train_idx], fm.y[train_idx]
        X_val, y_val = fm.X[val_idx], fm.y[val_idx]

        # Fit supervised tabular models (XGBoost calibrated on chronological validation split)
        self.logistic_baseline.fit(X_train, y_train)
        self.gbdt_model.fit(X_train, y_train)
        self.xgb_model.fit(X_train, y_train, X_cal=X_val, y_cal=y_val)

        # Fit causal sequence model strictly on training slice
        all_seqs = build_causal_account_sequences(fm.X, fm.source_account_ids, seq_len=self.seq_len)
        self.seq_model.fit(all_seqs[train_idx], y_train)

        # Fit unsupervised zero-day detectors strictly on normal training transactions
        normal_mask = y_train == 0
        X_normal = X_train[normal_mask] if np.any(normal_mask) else X_train
        self.iso_detector.fit(X_normal)
        self.vae_detector.fit(X_normal)

        self._feature_mean = np.mean(X_normal, axis=0)
        self._feature_std = np.std(X_normal, axis=0) + 1e-6
        self._fitted = True

        # Tune asymmetric cost-sensitive threshold strictly on chronological validation split
        val_probs, _, _ = self.predict_batch(fm, val_idx)
        best_t, _ = optimize_cost_threshold(
            y_val,
            val_probs,
            fm.amounts[val_idx],
            fp_investigation_cost=fp_investigation_cost,
        )
        self.decision_threshold = best_t
        return self

    def predict_batch(
        self,
        fm: FeatureMatrix,
        indices: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Return (ensemble_probs, epistemic_std, per_model_scores) for requested indices."""
        if not self._fitted:
            raise RuntimeError("FraudIntelligenceEngine must be fitted before prediction.")

        all_seqs = build_causal_account_sequences(fm.X, fm.source_account_ids, seq_len=self.seq_len)
        idx = np.arange(len(fm.X)) if indices is None else np.asarray(indices, dtype=np.int64)
        X_sub = fm.X[idx]
        S_sub = all_seqs[idx]

        p_xgb = self.xgb_model.predict_proba(X_sub)
        p_gbdt = self.gbdt_model.predict_proba(X_sub)
        p_tcn = self.seq_model.predict_proba(S_sub)
        s_iso = self.iso_detector.anomaly_score(X_sub)
        s_vae = self.vae_detector.anomaly_score(X_sub)

        # Supervised ensemble weighted toward calibrated XGBoost + HistGBDT + sequence TCN
        supervised_stack = np.vstack([p_xgb, p_gbdt, p_tcn])
        ensemble_prob = np.clip(0.50 * p_xgb + 0.30 * p_gbdt + 0.20 * p_tcn, 0.0, 1.0)
        epistemic_std = np.std(supervised_stack, axis=0)

        components = {
            "xgboost": p_xgb,
            "hist_gbdt": p_gbdt,
            "sequence_tcn": p_tcn,
            "isolation_zeroday": s_iso,
            "vae_zeroday": s_vae,
            "logistic_baseline": self.logistic_baseline.predict_proba(X_sub),
        }
        return ensemble_prob, epistemic_std, components

    def assess_transaction(
        self,
        fm: FeatureMatrix,
        row_index: int,
    ) -> EngineAssessment:
        """Produce a governed, uncertainty-aware EngineAssessment for a single transaction."""
        probs, epi_arr, comps = self.predict_batch(fm, np.array([row_index]))
        p = float(probs[0])
        epi = float(epi_arr[0])
        aleatoric = float(np.sqrt(max(0.0, p * (1.0 - p))))
        total_u = float(np.sqrt(epi**2 + aleatoric**2))
        zeroday = float(0.5 * (comps["isolation_zeroday"][0] + comps["vae_zeroday"][0]))

        # Distribution-shift / zero-day signal when unsupervised anomaly spikes despite low supervised score
        shift_flag = bool(zeroday >= 0.85 and p < self.decision_threshold)
        abstained = bool(epi >= self.epistemic_abstention_threshold)

        if abstained:
            rec = DecisionRecommendation.ABSTAIN_INSUFFICIENT_EVIDENCE
            abst_reason = f"High model disagreement (epistemic={epi:.3f} >= {self.epistemic_abstention_threshold})"
        elif shift_flag:
            rec = DecisionRecommendation.FLAG_DISTRIBUTION_SHIFT
            abst_reason = None
        elif p >= self.decision_threshold:
            rec = DecisionRecommendation.PRIORITIZE_INVESTIGATION
            abst_reason = None
        else:
            rec = DecisionRecommendation.MONITOR
            abst_reason = None

        # Top behavioral feature deviations vs normal baseline as interpretable evidence
        assert self._feature_mean is not None and self._feature_std is not None
        z_devs = (fm.X[row_index] - self._feature_mean) / self._feature_std
        top_idx = np.argsort(-np.abs(z_devs))[:4]
        top_evidence = {
            FEATURE_NAMES[j]: round(float(z_devs[j]), 3) for j in top_idx
        }

        return EngineAssessment(
            engine_id=self.engine_id,
            scale=self.scale,
            entity_id=fm.source_entity_ids[row_index],
            as_of=datetime.fromtimestamp(float(fm.timestamps[row_index]), tz=timezone.utc),
            point_estimate=p,
            metric_name="fraud_probability",
            uncertainty=UncertaintyEstimate(
                epistemic=epi,
                aleatoric=aleatoric,
                total=total_u,
                distribution_shift_flag=shift_flag,
                abstained=abstained,
                abstention_reason=abst_reason,
            ),
            recommendation=rec,
            evidence={
                "transaction_id": fm.transaction_ids[row_index],
                "amount": float(fm.amounts[row_index]),
                "zero_day_anomaly_score": round(zeroday, 4),
                "component_scores": {k: round(float(v[0]), 4) for k, v in comps.items()},
                "top_feature_z_deviations": top_evidence,
            },
            assumptions=[
                "Strict point-in-time feature filtration (F_t)",
                "Supervised probabilities calibrated on chronological validation window",
            ],
            requires_human_review=True,
        )

    def assess(
        self,
        entity_id: str,
        as_of: datetime,
        context: dict[str, Any],
    ) -> EngineAssessment:
        """IntelligenceEngine protocol adapter expecting `feature_matrix` and `row_index` in context."""
        return self.assess_transaction(context["feature_matrix"], int(context["row_index"]))

    def evaluate_all_models(
        self,
        fm: FeatureMatrix,
        test_idx: np.ndarray,
        k_alerts: int = 50,
        fp_investigation_cost: float = 25.0,
        n_bootstrap: int = 200,
    ) -> dict[str, FraudEvaluationReport]:
        """Evaluate every baseline and the unified Engine 01 ensemble on the OOT test split."""
        ens_prob, _, comps = self.predict_batch(fm, test_idx)
        y_test = fm.y[test_idx]
        amts = fm.amounts[test_idx]

        candidates: dict[str, np.ndarray] = {
            "logistic_l2_balanced": comps["logistic_baseline"],
            "hist_gbdt": comps["hist_gbdt"],
            "xgboost_fraud": comps["xgboost"],
            "temporal_conv_sequence": comps["sequence_tcn"],
            "isolation_zeroday": comps["isolation_zeroday"],
            "vae_zeroday": comps["vae_zeroday"],
            "engine_01_ensemble": ens_prob,
        }
        reports: dict[str, FraudEvaluationReport] = {}
        for name, scores in candidates.items():
            reports[name] = evaluate_fraud_predictions(
                model_name=name,
                y_true=y_test,
                y_prob=scores,
                amounts=amts,
                threshold=self.decision_threshold,
                k_alerts=k_alerts,
                fp_investigation_cost=fp_investigation_cost,
                n_bootstrap=n_bootstrap,
                seed=self.seed,
            )
        return reports
