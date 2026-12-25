"""Engine 12 — Financial Digital Twin: Controlled Multi-Agent Experimentation Laboratory."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from astraea.interfaces import (
    DecisionRecommendation,
    EngineAssessment,
    RiskScale,
    UncertaintyEstimate,
)
from models.decision.optimizer import MILPInvestigationOptimizer, greedy_score_baseline
from simulation.agent_behaviour.agents import (
    BankAgent,
    BorrowerAgent,
    BusinessAgent,
    FraudsterAgent,
    InvestigatorAgent,
    MerchantAgent,
    RegulatorAgent,
)
from simulation.contagion.network_dynamics import ContagionStepSnapshot, EcosystemContagionPropagator
from simulation.economic_shocks.shocks import EconomicEnvironment, MacroShockSpec, MacroStateStep
from simulation.fraud_scenarios.scenarios import generate_step_alert_batch

DIGITAL_TWIN_DISCLAIMER = (
    "Controlled synthetic financial digital twin for ground-truth counterfactual & policy testing; "
    "does not claim to replicate the full real-world economy."
)


class DigitalTwinRunReport(BaseModel):
    scenario_name: str
    investigation_policy: str
    seed: int
    n_steps: int
    borrower_default_rate: float
    business_default_rate: float
    total_credit_loss: float
    total_fraud_attempted: float
    total_fraud_prevented: float
    total_fraud_net_loss: float
    total_investigation_spend: float
    net_investigation_utility: float
    false_positives_incurred: int
    fraudster_tactic_shifts: int
    insolvent_bank_count: int
    total_bank_equity_final: float
    regulator_interventions: int
    macro_path: list[MacroStateStep] = Field(default_factory=list)
    final_contagion: ContagionStepSnapshot
    disclaimer: str = DIGITAL_TWIN_DISCLAIMER


class CounterfactualComparisonReport(BaseModel):
    baseline_scenario: str
    stress_scenario: str
    causal_ate_default_rate: float
    causal_ate_credit_loss: float
    causal_ate_equity_erosion: float
    milp_vs_score_utility_gain: float
    milp_vs_score_fraud_prevented_gain: float
    replay_determinism_verified: bool
    disclaimer: str = DIGITAL_TWIN_DISCLAIMER


class FinancialDigitalTwin:
    """Engine 12: Deterministic multi-agent financial laboratory with exact paired counterfactuals."""

    engine_id: str = "engine_12_simulation"
    scale: RiskScale = RiskScale.MACRO

    def __init__(
        self,
        n_borrowers: int = 300,
        n_businesses: int = 40,
        n_banks: int = 5,
        n_merchants: int = 15,
        n_fraudsters: int = 6,
        investigator_budget_per_step: float = 400.0,
    ) -> None:
        self.n_borrowers = n_borrowers
        self.n_businesses = n_businesses
        self.n_banks = n_banks
        self.n_merchants = n_merchants
        self.n_fraudsters = n_fraudsters
        self.investigator_budget_per_step = investigator_budget_per_step
        self.macro_env = EconomicEnvironment()
        self.contagion_prop = EcosystemContagionPropagator()
        self.milp_opt = MILPInvestigationOptimizer(uncertainty_penalty_lambda=35.0)

    def run(
        self,
        n_steps: int = 16,
        shock: MacroShockSpec | None = None,
        investigation_policy: Literal["milp_expected_utility", "greedy_score_only"] = "milp_expected_utility",
        seed: int = 42,
    ) -> DigitalTwinRunReport:
        active_shock = shock or MacroShockSpec()
        # Separate RNG streams so macro shocks & policy changes never desynchronize agent draws!
        rng_init = np.random.default_rng(seed)
        rng_credit = np.random.default_rng(seed + 1001)
        rng_fraud = np.random.default_rng(seed + 2002)

        macro_path = self.macro_env.generate_path(n_steps=n_steps, shock=active_shock, seed=seed + 3003)

        # Initialize ecosystem agents
        banks = [
            BankAgent(
                agent_id=f"bank_{i:02d}",
                tier1_capital=float(rng_init.uniform(2_500_000, 4_500_000)),
                initial_capital=0.0,
                liquid_assets=float(rng_init.uniform(3_500_000, 6_000_000)),
            )
            for i in range(self.n_banks)
        ]
        for b in banks:
            b.initial_capital = b.tier1_capital
        bank_map = {b.agent_id: b for b in banks}

        # Interbank liability network (ring + core exposures)
        interbank_L = np.zeros((self.n_banks, self.n_banks), dtype=np.float64)
        for i in range(self.n_banks):
            interbank_L[i, (i + 1) % self.n_banks] = float(rng_init.uniform(400_000, 900_000))
            if i > 0:
                interbank_L[i, 0] = float(rng_init.uniform(300_000, 700_000))

        borrowers = [
            BorrowerAgent(
                agent_id=f"borr_{i:04d}",
                bank_id=banks[i % self.n_banks].agent_id,
                monthly_income=float(rng_init.uniform(3_500, 12_000)),
                debt_balance=float(rng_init.uniform(15_000, 95_000)),
                interest_rate=float(rng_init.uniform(0.06, 0.14)),
                cash_buffer=float(rng_init.uniform(2_500, 18_000)),
                credit_quality_z=float(rng_init.normal(0.0, 1.0)),
            )
            for i in range(self.n_borrowers)
        ]

        businesses = [
            BusinessAgent(
                agent_id=f"biz_{i:03d}",
                bank_id=banks[i % self.n_banks].agent_id,
                sector=("manufacturing" if i % 2 == 0 else "services"),
                base_revenue=float(rng_init.uniform(40_000, 220_000)),
                debt_obligation=float(rng_init.uniform(120_000, 650_000)),
                cash_buffer=float(rng_init.uniform(25_000, 140_000)),
                supplier_ids=[f"biz_{(i + 1) % self.n_businesses:03d}"],
            )
            for i in range(self.n_businesses)
        ]
        biz_map = {bz.agent_id: bz for bz in businesses}

        _merchants = [
            MerchantAgent(agent_id=f"merch_{i:02d}", category="retail", base_volume=50_000.0)
            for i in range(self.n_merchants)
        ]
        fraudsters = [
            FraudsterAgent(
                agent_id=f"fraudster_{i:02d}",
                tactic=("ato_burst", "mule_ring", "structuring")[i % 3],
                skill_level=float(rng_init.uniform(0.45, 0.75)),
            )
            for i in range(self.n_fraudsters)
        ]
        fraudster_map = {f.agent_id: f for f in fraudsters}
        investigator = InvestigatorAgent(
            agent_id="inv_team", budget_per_step=self.investigator_budget_per_step
        )
        regulator = RegulatorAgent()

        tot_credit_loss = 0.0
        tot_fraud_attempted = 0.0
        tot_fraud_prevented = 0.0
        tot_fraud_net_loss = 0.0
        tot_inv_spend = 0.0
        tot_inv_utility = 0.0
        tot_fps = 0
        final_contagion: ContagionStepSnapshot | None = None

        for step_idx in range(n_steps):
            ms = macro_path[step_idx]
            rate_delta = max(0.0, (ms.policy_rate - 4.0) / 100.0)
            unemp_stress = max(0.0, (ms.unemployment_rate - 4.2) / 10.0)

            # 1. Borrower cashflow & default dynamics
            u_borr = rng_credit.random(len(borrowers))
            for idx_b, bor in enumerate(borrowers):
                if bor.defaulted:
                    continue
                # Probability of income disruption scales with macro unemployment
                income_hit = 0.45 if u_borr[idx_b] < (0.04 + 0.65 * unemp_stress) else 1.0
                net_cf = bor.monthly_income * income_hit * 0.30 - bor.debt_balance * (
                    (bor.interest_rate + rate_delta) / 12.0 + 0.02
                )
                bor.cash_buffer += net_cf
                if bor.cash_buffer < 0.0:
                    bor.defaulted = True
                    bor.default_step = step_idx
                    loss = bor.debt_balance * 0.55
                    tot_credit_loss += loss
                    bk = bank_map[bor.bank_id]
                    bk.tier1_capital -= loss
                    bk.liquid_assets = max(0.0, bk.liquid_assets - loss)
                    bk.cumulative_credit_loss += loss

            # 2. Business revenue, counterparty supplier shock & default dynamics
            u_biz = rng_credit.normal(0.0, 0.08, size=len(businesses))
            for idx_z, bz in enumerate(businesses):
                if bz.defaulted:
                    continue
                supplier_distress = sum(1 for sid in bz.supplier_ids if biz_map[sid].defaulted)
                rev = bz.base_revenue * ms.demand_index * (1.0 - 0.30 * supplier_distress + u_biz[idx_z])
                debt_svc = bz.debt_obligation * ((0.08 + rate_delta) / 12.0 + 0.025)
                bz.cash_buffer += rev * 0.14 - debt_svc
                if bz.cash_buffer < 0.0:
                    bz.defaulted = True
                    bz.default_step = step_idx
                    loss = bz.debt_obligation * 0.50
                    tot_credit_loss += loss
                    bk = bank_map[bz.bank_id]
                    bk.tier1_capital -= loss
                    bk.liquid_assets = max(0.0, bk.liquid_assets - loss)
                    bk.cumulative_credit_loss += loss

            # 3. Fraud wave generation & Investigation Policy Execution (MILP vs Score-Only)
            cands, is_fraud, alert_banks = generate_step_alert_batch(
                step=step_idx,
                fraudsters=fraudsters,
                banks=banks,
                n_legit_alerts=24,
                rng=rng_fraud,
                macro_stress_z=ms.macro_stress_z,
            )
            if investigation_policy == "milp_expected_utility":
                decision = self.milp_opt.optimize(cands, budget=investigator.budget_per_step)
            else:
                decision = greedy_score_baseline(cands, budget=investigator.budget_per_step)

            selected_set = set(decision.selected_indices)
            tot_inv_spend += decision.total_investigation_cost

            for i, c in enumerate(cands):
                bk = bank_map[alert_banks[i]]
                if is_fraud[i] == 1:
                    tot_fraud_attempted += c.expected_loss_exposure
                    if i in selected_set:
                        saved = c.expected_loss_exposure * c.recovery_efficiency
                        rem_loss = c.expected_loss_exposure - saved
                        tot_fraud_prevented += saved
                        tot_fraud_net_loss += rem_loss
                        tot_inv_utility += saved - c.investigation_cost
                        bk.tier1_capital -= rem_loss
                        bk.cumulative_fraud_loss += rem_loss
                        if c.entity_id in fraudster_map:
                            fraudster_map[c.entity_id].adapt_if_caught()
                    else:
                        tot_fraud_net_loss += c.expected_loss_exposure
                        bk.tier1_capital -= c.expected_loss_exposure
                        bk.cumulative_fraud_loss += c.expected_loss_exposure
                        if c.entity_id in fraudster_map:
                            fraudster_map[c.entity_id].total_stolen += c.expected_loss_exposure
                else:
                    if i in selected_set:
                        tot_fps += 1
                        tot_inv_utility -= c.customer_friction_cost + c.investigation_cost

            # 4. Contagion & Regulator Capital Monitoring
            final_contagion = self.contagion_prop.evaluate_step(step_idx, banks, interbank_L)
            avg_cap_ratio = float(np.mean([b.tier1_capital / b.initial_capital for b in banks]))
            if avg_cap_ratio < 0.70:
                regulator.countercyclical_buffer_active = True
                regulator.interventions_triggered += 1

        assert final_contagion is not None
        return DigitalTwinRunReport(
            scenario_name=active_shock.name,
            investigation_policy=investigation_policy,
            seed=seed,
            n_steps=n_steps,
            borrower_default_rate=round(sum(1 for b in borrowers if b.defaulted) / len(borrowers), 4),
            business_default_rate=round(sum(1 for bz in businesses if bz.defaulted) / len(businesses), 4),
            total_credit_loss=round(tot_credit_loss, 2),
            total_fraud_attempted=round(tot_fraud_attempted, 2),
            total_fraud_prevented=round(tot_fraud_prevented, 2),
            total_fraud_net_loss=round(tot_fraud_net_loss, 2),
            total_investigation_spend=round(tot_inv_spend, 2),
            net_investigation_utility=round(tot_inv_utility, 2),
            false_positives_incurred=tot_fps,
            fraudster_tactic_shifts=sum(f.tactic_shifts for f in fraudsters),
            insolvent_bank_count=len(final_contagion.insolvent_banks),
            total_bank_equity_final=final_contagion.total_bank_equity_remaining,
            regulator_interventions=regulator.interventions_triggered,
            macro_path=macro_path,
            final_contagion=final_contagion,
        )

    def compare_counterfactual_worlds(
        self,
        stress_shock: MacroShockSpec,
        n_steps: int = 16,
        seed: int = 42,
    ) -> tuple[CounterfactualComparisonReport, dict[str, DigitalTwinRunReport]]:
        """Run exact seed-paired counterfactual worlds: Baseline vs Stress, and MILP vs Score-Only."""
        base_milp = self.run(n_steps=n_steps, shock=MacroShockSpec(name="baseline"), investigation_policy="milp_expected_utility", seed=seed)
        base_milp_repeat = self.run(n_steps=n_steps, shock=MacroShockSpec(name="baseline"), investigation_policy="milp_expected_utility", seed=seed)
        stress_milp = self.run(n_steps=n_steps, shock=stress_shock, investigation_policy="milp_expected_utility", seed=seed)
        stress_score = self.run(n_steps=n_steps, shock=stress_shock, investigation_policy="greedy_score_only", seed=seed)

        det_ok = (
            base_milp.total_credit_loss == base_milp_repeat.total_credit_loss
            and base_milp.net_investigation_utility == base_milp_repeat.net_investigation_utility
        )
        comp = CounterfactualComparisonReport(
            baseline_scenario=base_milp.scenario_name,
            stress_scenario=stress_milp.scenario_name,
            causal_ate_default_rate=round(stress_milp.borrower_default_rate - base_milp.borrower_default_rate, 4),
            causal_ate_credit_loss=round(stress_milp.total_credit_loss - base_milp.total_credit_loss, 2),
            causal_ate_equity_erosion=round(base_milp.total_bank_equity_final - stress_milp.total_bank_equity_final, 2),
            milp_vs_score_utility_gain=round(stress_milp.net_investigation_utility - stress_score.net_investigation_utility, 2),
            milp_vs_score_fraud_prevented_gain=round(stress_milp.total_fraud_prevented - stress_score.total_fraud_prevented, 2),
            replay_determinism_verified=det_ok,
        )
        return comp, {
            "baseline_milp": base_milp,
            "stress_milp": stress_milp,
            "stress_score_only": stress_score,
        }

    def assess(
        self,
        entity_id: str,
        as_of: datetime,
        context: dict[str, Any],
    ) -> EngineAssessment:
        shock: MacroShockSpec = context.get(
            "shock",
            MacroShockSpec(
                name="adverse_recession",
                rate_hike_pct=2.5,
                unemployment_jump_pct=3.0,
                demand_contraction_pct=0.18,
            ),
        )
        comp, worlds = self.compare_counterfactual_worlds(shock, n_steps=int(context.get("n_steps", 14)), seed=int(context.get("seed", 42)))
        stress_rep = worlds["stress_milp"]
        return EngineAssessment(
            engine_id=self.engine_id,
            scale=self.scale,
            entity_id=entity_id,
            as_of=as_of,
            point_estimate=stress_rep.borrower_default_rate,
            metric_name="simulated_stress_borrower_default_rate",
            uncertainty=UncertaintyEstimate(
                epistemic=0.0,
                aleatoric=round(abs(comp.causal_ate_default_rate) * 0.1, 4),
                total=round(abs(comp.causal_ate_default_rate) * 0.1, 4),
            ),
            recommendation=(
                DecisionRecommendation.PRIORITIZE_INVESTIGATION
                if stress_rep.insolvent_bank_count > 0 or comp.causal_ate_default_rate >= 0.08
                else DecisionRecommendation.MONITOR
            ),
            evidence={
                "counterfactual_comparison": comp.model_dump(),
                "stress_world_summary": stress_rep.model_dump(exclude={"macro_path"}),
            },
            assumptions=[
                DIGITAL_TWIN_DISCLAIMER,
                "Paired PRNG seeds isolate exact counterfactual treatment effects",
            ],
            requires_human_review=True,
        )
