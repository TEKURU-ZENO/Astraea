"""Structured registry of ASTRAEA Phase 0 research questions, hypotheses, papers, and arms."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ResearchHypothesis(BaseModel):
    """Falsifiable scientific hypothesis anchored to a flagship research question."""

    rq_id: str
    hypothesis_id: str
    question: str
    statement: str
    primary_engines: list[str]
    primary_metrics: list[str]
    target_paper: str


class ExperimentArm(BaseModel):
    """One arm of the central Unified vs. Isolated experiment."""

    arm_id: str
    name: str
    description: str
    includes_shared_representation: bool
    includes_temporal_graph: bool
    includes_uncertainty: bool
    includes_causal_and_decision: bool


RESEARCH_HYPOTHESES: tuple[ResearchHypothesis, ...] = (
    ResearchHypothesis(
        rq_id="RQ1",
        hypothesis_id="H1",
        question=(
            "Can temporal heterogeneous graph learning improve early financial crime discovery "
            "over tabular and static graph baselines?"
        ),
        statement=(
            "Incorporating temporal edge dynamics and heterogeneous entity neighborhoods yields "
            "statistically significant gains in PR-AUC, Recall@K, and detection lead time on "
            "strict chronological out-of-time splits."
        ),
        primary_engines=["engine_01_fraud", "engine_02_crime_network"],
        primary_metrics=["pr_auc", "recall_at_k", "network_recall", "detection_lead_time"],
        target_paper="Paper 2: Early Discovery of Coordinated Financial Crime",
    ),
    ResearchHypothesis(
        rq_id="RQ2",
        hypothesis_id="H2",
        question=(
            "Can a shared multi-scale temporal financial representation improve multiple downstream "
            "tasks without harmful negative transfer?"
        ),
        statement=(
            "Self-supervised and multi-task temporal-relational representations with task-specific "
            "heads outperform isolated baselines on cross-task transfer and low-label regimes "
            "while bounding negative transfer within 1 SE."
        ),
        primary_engines=["engine_11_affm", "engine_01_fraud", "engine_03_credit_risk"],
        primary_metrics=["transfer_delta", "negative_transfer_matrix", "oot_ece"],
        target_paper="Paper 1: Unified Temporal Financial Representations",
    ),
    ResearchHypothesis(
        rq_id="RQ3",
        hypothesis_id="H3",
        question=(
            "Can causal and dynamic credit models separate borrower-specific deterioration from "
            "macroeconomic shocks better than correlational models?"
        ),
        statement=(
            "Structural/DML causal models combined with dynamic survival hazards achieve lower "
            "counterfactual error in controlled simulations and superior out-of-time PD calibration "
            "across macroeconomic regime shifts."
        ),
        primary_engines=["engine_03_credit_risk", "engine_04_econometrics", "engine_05_causal"],
        primary_metrics=["counterfactual_rmse", "horizon_brier", "ece", "c_index"],
        target_paper="Paper 3: Causal and Dynamic Credit Deterioration Modelling",
    ),
    ResearchHypothesis(
        rq_id="RQ4",
        hypothesis_id="H4",
        question=(
            "Can uncertainty-aware selective prediction and decision-theoretic optimization "
            "reduce costly false positives under fixed investigation capacity?"
        ),
        statement=(
            "Combining calibrated epistemic/aleatoric uncertainty, conformal abstention, and "
            "budget-constrained expected-utility optimization achieves higher expected loss "
            "prevented per investigator hour than fixed-threshold ranking."
        ),
        primary_engines=["engine_07_bayesian", "engine_09_decision"],
        primary_metrics=["expected_utility", "false_positive_cost", "risk_coverage_aurc"],
        target_paper="Paper 5: Uncertainty-Aware Financial Investigation Optimization",
    ),
    ResearchHypothesis(
        rq_id="RQ5",
        hypothesis_id="H5",
        question=(
            "Can graph-based stress propagation and adversarial robustness improve portfolio tail "
            "risk quantification and stability under evolving threats?"
        ),
        statement=(
            "Coupling copula default portfolios with counterparty contagion graphs and DRO/drift "
            "adaptation improves tail-risk ES backtesting and limits PR-AUC decay under evolving "
            "synthetic adversaries."
        ),
        primary_engines=[
            "engine_06_adversarial",
            "engine_08_systemic_risk",
            "engine_12_simulation",
        ],
        primary_metrics=["es_backtest_pvalue", "adversarial_pr_auc", "drift_recovery_steps"],
        target_paper="Paper 4: Adversarially Robust Financial Intelligence",
    ),
)

CENTRAL_EXPERIMENT_ARMS: tuple[ExperimentArm, ...] = (
    ExperimentArm(
        arm_id="MODEL_A",
        name="Isolated Specialized Baselines",
        description="Independent task-specific models for fraud, credit risk, and macro/portfolio risk.",
        includes_shared_representation=False,
        includes_temporal_graph=False,
        includes_uncertainty=False,
        includes_causal_and_decision=False,
    ),
    ExperimentArm(
        arm_id="MODEL_B",
        name="Shared Representation + Task Heads",
        description="Shared temporal/tabular financial representation with independent task-specific heads.",
        includes_shared_representation=True,
        includes_temporal_graph=False,
        includes_uncertainty=False,
        includes_causal_and_decision=False,
    ),
    ExperimentArm(
        arm_id="MODEL_C",
        name="Shared Temporal Graph + Probabilistic Uncertainty",
        description="Shared temporal heterogeneous graph encoder with calibrated Bayesian/conformal uncertainty.",
        includes_shared_representation=True,
        includes_temporal_graph=True,
        includes_uncertainty=True,
        includes_causal_and_decision=False,
    ),
    ExperimentArm(
        arm_id="MODEL_D",
        name="Full ASTRAEA Architecture",
        description=(
            "Unified temporal graph + calibrated uncertainty + causal attribution + "
            "decision-theoretic investigation optimization + systemic contagion."
        ),
        includes_shared_representation=True,
        includes_temporal_graph=True,
        includes_uncertainty=True,
        includes_causal_and_decision=True,
    ),
)


def list_hypotheses() -> list[ResearchHypothesis]:
    return list(RESEARCH_HYPOTHESES)


def list_experiment_arms() -> list[ExperimentArm]:
    return list(CENTRAL_EXPERIMENT_ARMS)
