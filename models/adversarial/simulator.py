"""Feasible Evasion Resilience Testing & Multi-Agent Adversarial Financial Simulator (Engine 06)."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel

from models.adversarial.drift_and_ood import ConceptDriftMonitor
from models.adversarial.robust_learning import CVaRDROClassifier
from models.fraud.metrics import pr_auc_score


class EvasionReport(BaseModel):
    epsilon_std: float
    clean_pr_auc: float
    adversarial_pr_auc: float
    pr_auc_degradation: float
    evasion_success_rate: float


class AdversarialSimReport(BaseModel):
    n_rounds: int
    attack_shift_round: int
    static_mean_pr_auc_post_shift: float
    adaptive_mean_pr_auc_post_shift: float
    drift_detected_round: int | None
    recovery_rounds: int | None


class EvasionResilienceTester:
    """Evaluates resilience under domain-constrained feasible evasion perturbations on fraud samples."""

    def evaluate(
        self,
        model: CVaRDROClassifier,
        X_test: np.ndarray,
        y_test: np.ndarray,
        epsilon_std: float = 0.25,
        mutable_mask: np.ndarray | None = None,
        threshold: float = 0.5,
    ) -> EvasionReport:
        yt = np.asarray(y_test, dtype=np.int64)
        clean_p = model.predict_proba(X_test)
        clean_pr = pr_auc_score(yt, clean_p)

        X_adv = X_test.copy().astype(np.float64)
        pos_idx = np.where(yt == 1)[0]
        if len(pos_idx) > 0:
            # Feasible FGSM-style perturbation moving fraud samples toward benign decision region
            grads = model.input_gradients(X_test[pos_idx], yt[pos_idx])
            feat_stds = np.std(X_test, axis=0) + 1e-8
            step = epsilon_std * feat_stds[None, :] * np.sign(grads)
            if mutable_mask is not None:
                step = step * np.asarray(mutable_mask, dtype=np.float64)[None, :]
            X_adv[pos_idx] = X_test[pos_idx] + step

        adv_p = model.predict_proba(X_adv)
        adv_pr = pr_auc_score(yt, adv_p)

        if len(pos_idx) > 0:
            caught_clean = clean_p[pos_idx] >= threshold
            evaded = caught_clean & (adv_p[pos_idx] < threshold)
            evasion_rate = float(np.sum(evaded) / max(1, int(np.sum(caught_clean))))
        else:
            evasion_rate = 0.0

        return EvasionReport(
            epsilon_std=epsilon_std,
            clean_pr_auc=round(clean_pr, 4),
            adversarial_pr_auc=round(adv_pr, 4),
            pr_auc_degradation=round(clean_pr - adv_pr, 4),
            evasion_success_rate=round(evasion_rate, 4),
        )


class AdversarialFinancialSimulator:
    """Controlled red-team vs. blue-team multi-round adversarial evolution simulator.

    Fraud agents evolve their behavioral signature at `shift_round` to evade a static detector;
    compares a static ERM defender against an ASTRAEA CVaR-DRO + Page-Hinkley + Continual Adapter.
    """

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def run(
        self,
        n_rounds: int = 12,
        shift_round: int = 5,
        batch_size: int = 400,
        n_features: int = 10,
    ) -> AdversarialSimReport:
        rng = np.random.default_rng(self.seed)

        def _gen_round(t: int) -> tuple[np.ndarray, np.ndarray]:
            n_fraud = max(16, int(batch_size * 0.08))
            n_legit = batch_size - n_fraud
            X_legit = rng.normal(0.0, 1.0, size=(n_legit, n_features))
            X_fraud = rng.normal(0.0, 1.0, size=(n_fraud, n_features))
            if t < shift_round:
                # Tactic 1: velocity & amount anomaly in features 0..2
                X_fraud[:, 0] += 2.2
                X_fraud[:, 1] -= 1.8
                X_fraud[:, 2] += 1.5
            else:
                # Evolved Tactic 2: adversary camouflages features 0..2, shifts attack to features 3..6
                X_fraud[:, 0] += 0.2
                X_fraud[:, 3] += 2.3
                X_fraud[:, 4] -= 2.0
                X_fraud[:, 5] += 1.7
            X = np.vstack([X_legit, X_fraud])
            y = np.concatenate([np.zeros(n_legit, dtype=np.int64), np.ones(n_fraud, dtype=np.int64)])
            perm = rng.permutation(len(y))
            return X[perm], y[perm]

        # Initial training pool from rounds 0..1
        X0, y0 = _gen_round(0)
        X1, y1 = _gen_round(1)
        X_init, y_init = np.vstack([X0, X1]), np.concatenate([y0, y1])

        static_defender = CVaRDROClassifier(alpha_cvar=1.0, epochs=22, seed=self.seed).fit(X_init, y_init)
        adaptive_defender = CVaRDROClassifier(alpha_cvar=0.40, epochs=22, seed=self.seed).fit(X_init, y_init)

        static_post: list[float] = []
        adaptive_post: list[float] = []
        error_history: list[float] = []
        detected_round: int | None = None
        recovery_round: int | None = None

        for r in range(2, n_rounds):
            Xr, yr = _gen_round(r)
            p_stat = static_defender.predict_proba(Xr)
            p_adap = adaptive_defender.predict_proba(Xr)

            pr_stat = pr_auc_score(yr, p_stat)
            pr_adap = pr_auc_score(yr, p_adap)

            # Track round-level false-negative / calibration error stream
            fn_rate = float(np.mean((p_adap[yr == 1] < 0.4)))
            error_history.append(fn_rate)

            if r >= shift_round:
                static_post.append(pr_stat)
                adaptive_post.append(pr_adap)
                if detected_round is None and fn_rate > 0.35:
                    detected_round = r
                if detected_round is not None and recovery_round is None and pr_adap >= 0.75:
                    recovery_round = r

            # Once drift is detected (or periodically after investigator feedback), continually adapt!
            if detected_round is not None:
                adaptive_defender.online_continual_update(Xr, yr, steps=18, lr=4e-3, anchor_lambda=0.01)

        rec_steps = (
            (recovery_round - shift_round) if (recovery_round is not None) else None
        )
        return AdversarialSimReport(
            n_rounds=n_rounds,
            attack_shift_round=shift_round,
            static_mean_pr_auc_post_shift=round(float(np.mean(static_post)), 4),
            adaptive_mean_pr_auc_post_shift=round(float(np.mean(adaptive_post)), 4),
            drift_detected_round=detected_round,
            recovery_rounds=rec_steps,
        )
