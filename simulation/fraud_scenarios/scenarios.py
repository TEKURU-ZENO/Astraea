"""Adversarial Fraud Scenario Generator for Engine 12 Digital Twin."""

from __future__ import annotations

import numpy as np

from models.decision.optimizer import InvestigationCandidate
from simulation.agent_behaviour.agents import BankAgent, FraudsterAgent


def generate_step_alert_batch(
    step: int,
    fraudsters: list[FraudsterAgent],
    banks: list[BankAgent],
    n_legit_alerts: int,
    rng: np.random.Generator,
    macro_stress_z: float = 0.0,
) -> tuple[list[InvestigationCandidate], np.ndarray, list[str]]:
    """Generate a mixed batch of real fraudulent attacks and noisy legitimate alerts at time `step`.

    Returns (candidates, ground_truth_is_fraud, bank_ids_at_risk).
    """
    candidates: list[InvestigationCandidate] = []
    truth: list[int] = []
    bank_ids: list[str] = []

    # Higher macro stress slightly elevates fraud volume & attempt sizes
    stress_mult = 1.0 + 0.15 * max(0.0, -macro_stress_z)

    # 1. Fraudster attempts
    for f_idx, fr in enumerate(fraudsters):
        n_attempts = int(rng.integers(2, 5))
        for a in range(n_attempts):
            bank = banks[int(rng.integers(0, len(banks)))]
            if fr.tactic == "ato_burst":
                amt = float(rng.uniform(1_500, 12_000) * stress_mult)
                base_p = float(np.clip(0.88 - 0.25 * fr.skill_level + rng.normal(0, 0.08), 0.20, 0.98))
                queue = "fraud"
            elif fr.tactic == "mule_ring":
                amt = float(rng.uniform(6_000, 35_000) * stress_mult)
                base_p = float(np.clip(0.82 - 0.28 * fr.skill_level + rng.normal(0, 0.10), 0.18, 0.96))
                queue = "aml_network"
            else:  # structuring
                amt = float(rng.uniform(9_000, 9_950) * stress_mult)
                base_p = float(np.clip(0.80 - 0.22 * fr.skill_level + rng.normal(0, 0.09), 0.20, 0.95))
                queue = "aml_network"

            candidates.append(
                InvestigationCandidate(
                    case_id=f"sim_s{step:02d}_f{f_idx}_{a}",
                    entity_id=fr.agent_id,
                    queue=queue,
                    risk_probability=base_p,
                    expected_loss_exposure=round(amt, 2),
                    epistemic_uncertainty=float(rng.uniform(0.02, 0.14)),
                    evidence_quality=float(rng.uniform(0.6, 0.98)),
                    urgency=float(rng.uniform(0.5, 1.0)),
                    investigation_cost=25.0 if queue == "fraud" else 45.0,
                    customer_friction_cost=15.0,
                )
            )
            truth.append(1)
            bank_ids.append(bank.agent_id)

    # 2. Noisy legitimate false-alarm alerts (some high-score low-dollar, some medium-score high-dollar)
    for j in range(n_legit_alerts):
        bank = banks[int(rng.integers(0, len(banks)))]
        amt = float(np.exp(rng.normal(6.0, 1.4)))  # wide dollar range $50 - $20,000
        # Legitimate high-score false positives create realistic tension between score-only & utility policies
        p_fp = float(np.clip(rng.beta(1.5, 4.5), 0.02, 0.82))
        candidates.append(
            InvestigationCandidate(
                case_id=f"sim_s{step:02d}_legit_{j}",
                entity_id=f"legit_ent_{j:03d}",
                queue="fraud" if j % 3 != 0 else "aml_network",
                risk_probability=p_fp,
                expected_loss_exposure=round(min(40_000.0, amt), 2),
                epistemic_uncertainty=float(rng.uniform(0.05, 0.22)),
                evidence_quality=float(rng.uniform(0.3, 0.85)),
                urgency=float(rng.uniform(0.1, 0.7)),
                investigation_cost=25.0 if j % 3 != 0 else 45.0,
                customer_friction_cost=20.0,
            )
        )
        truth.append(0)
        bank_ids.append(bank.agent_id)

    return candidates, np.asarray(truth, dtype=np.int64), bank_ids
