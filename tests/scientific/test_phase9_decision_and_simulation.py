"""Scientific tests for Phase 9 — Engine 09 Decision Optimization & Engine 12 Digital Twin."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from models.decision.bandits_and_active import (
    ActiveLearningQuerySelector,
    LinUCBInvestigationBandit,
    PrimalDualConstrainedRLPolicy,
)
from models.decision.engine import DecisionOptimizationEngine
from models.decision.optimizer import (
    InvestigationCandidate,
    MILPInvestigationOptimizer,
    greedy_score_baseline,
)
from simulation.economic_shocks.shocks import MacroShockSpec
from simulation.financial_world.digital_twin import FinancialDigitalTwin


@pytest.mark.scientific
def test_engine09_milp_pareto_bandit_constrained_rl_and_active_learning() -> None:
    # Construct alerts where high-score low-dollar cases compete with slightly lower-score high-dollar cases
    candidates = [
        # 5 high-score ($0.95) tiny-amount ($40) cases -> low net utility
        *[
            InvestigationCandidate(
                case_id=f"tiny_{i}",
                entity_id=f"e_tiny_{i}",
                queue="fraud",
                risk_probability=0.95,
                expected_loss_exposure=40.0,
                investigation_cost=25.0,
            )
            for i in range(5)
        ],
        # 5 medium-high score (0.75) high-amount ($4,000) cases -> huge expected utility!
        *[
            InvestigationCandidate(
                case_id=f"whale_{i}",
                entity_id=f"e_whale_{i}",
                queue="aml_network",
                risk_probability=0.75,
                expected_loss_exposure=4_000.0,
                investigation_cost=40.0,
            )
            for i in range(5)
        ],
    ]

    opt = MILPInvestigationOptimizer(uncertainty_penalty_lambda=10.0)
    res_milp = opt.optimize(candidates, budget=125.0, queue_capacities={"aml_network": 3, "fraud": 5})
    res_score = greedy_score_baseline(candidates, budget=125.0)

    # Strict budget & queue capacity adherence
    assert res_milp.total_investigation_cost <= 125.0 + 1e-6
    assert sum(1 for cid in res_milp.selected_case_ids if cid.startswith("whale_")) <= 3
    # MILP dominates greedy score-only dramatically on expected utility & loss prevented
    assert res_milp.expected_net_utility > res_score.expected_net_utility + 5_000.0
    assert res_milp.expected_loss_prevented > res_score.expected_loss_prevented + 5_000.0

    # Pareto frontier tightens expected FPs as cap decreases
    pareto = opt.pareto_frontier(candidates, budget=200.0, fp_caps=[0.3, 1.5])
    assert pareto[0].expected_false_positives <= 0.3 + 1e-6
    assert pareto[1].expected_loss_prevented >= pareto[0].expected_loss_prevented

    # LinUCB Contextual Bandit learns positive reward signal online
    rng = np.random.default_rng(42)
    bandit = LinUCBInvestigationBandit(context_dim=4, alpha_ucb=0.5)
    true_theta = np.array([0.0, 200.0, 50.0, -30.0])
    for _ in range(15):
        ctx = rng.normal(0.0, 1.0, size=(30, 4))
        ctx[:, 0] = 1.0
        sel = bandit.select_under_budget(ctx, np.full(30, 25.0), budget=125.0)
        rewards = ctx[sel] @ true_theta + rng.normal(0.0, 5.0, len(sel))
        bandit.update(ctx[sel], rewards)
    assert bandit.n_updates >= 50

    # Primal-Dual Constrained RL updates shadow prices cleanly
    pdrl = PrimalDualConstrainedRLPolicy(budget_per_round=100.0, max_fp_rate=0.30)
    sel_rl = pdrl.select_and_step(
        expected_rewards=np.array([500.0, 400.0, 5.0, 10.0]),
        risk_probs=np.array([0.9, 0.8, 0.1, 0.2]),
        costs=np.full(4, 25.0),
    )
    assert len(sel_rl) >= 2

    # Active Learning picks highest epistemic * log(exposure) queries
    al = ActiveLearningQuerySelector().select_queries(
        epistemic_uncertainty=np.array([0.01, 0.30, 0.02, 0.25]),
        exposures=np.array([100.0, 5000.0, 200.0, 100.0]),
        n_queries=2,
    )
    assert al[0] == 1

    # Governed Engine 09 assessment
    eng = DecisionOptimizationEngine()
    assessment = eng.assess(
        entity_id="soc_queue",
        as_of=datetime.now(timezone.utc),
        context={"candidates": candidates, "budget": 125.0},
    )
    assert assessment.engine_id == "engine_09_decision"
    assert assessment.evidence["utility_gain_over_score_only"] > 0.0
    assert assessment.requires_human_review is True


@pytest.mark.scientific
def test_engine12_digital_twin_determinism_counterfactual_ate_and_policy_gain() -> None:
    twin = FinancialDigitalTwin(
        n_borrowers=180,
        n_businesses=25,
        n_banks=4,
        n_fraudsters=5,
        investigator_budget_per_step=300.0,
    )
    shock = MacroShockSpec(
        name="recession_shock",
        shock_start_step=3,
        shock_duration_steps=5,
        rate_hike_pct=3.5,
        unemployment_jump_pct=4.0,
        demand_contraction_pct=0.25,
    )
    comp, worlds = twin.compare_counterfactual_worlds(shock, n_steps=12, seed=42)

    assert comp.replay_determinism_verified is True
    # Adverse recession shock must strictly increase credit defaults and losses vs baseline
    assert comp.causal_ate_default_rate > 0.0
    assert comp.causal_ate_credit_loss > 0.0
    assert comp.causal_ate_equity_erosion > 0.0
    # MILP expected utility policy must strictly beat score-only policy inside Digital Twin
    assert comp.milp_vs_score_utility_gain > 0.0
    assert worlds["stress_milp"].fraudster_tactic_shifts >= 1

    # Governed Engine 12 assessment
    assessment = twin.assess("digital_twin_lab", datetime.now(timezone.utc), {"shock": shock, "n_steps": 10})
    assert assessment.engine_id == "engine_12_simulation"
    assert assessment.requires_human_review is True
