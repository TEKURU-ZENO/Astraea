"""ASTRAEA Multi-Scale Research & Inference Orchestrator (Section 9 Operational Workflow)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from astraea.config import AstraeaConfig
from astraea.interfaces import (
    DecisionRecommendation,
    EngineAssessment,
    RiskScale,
    UncertaintyEstimate,
)
from backend.workflows.cases import CaseManagementStore
from data.synthetic_generation.world_generator import generate_synthetic_financial_world
from governance.audit.ledger import AuditLedger
from governance.model_registry.registry import ModelRegistry
from governance.policy.engine import PolicyEngine
from knowledge.temporal_graph.graph import TemporalFinancialGraph
from models.credit_risk.engine import CreditRiskIntelligenceEngine
from models.credit_risk.lgd_ead_ecl import IFRS9ECLCalculator
from models.credit_risk.pd_models import PitTtcConverter
from models.crime_network.communities import detect_suspicious_communities
from models.crime_network.money_flow import TemporalMoneyFlowAnalyzer
from models.decision.engine import DecisionOptimizationEngine
from models.decision.optimizer import InvestigationCandidate
from models.systemic_risk.contagion import DebtRankContagionModel, EisenbergNoeClearingEngine
from models.systemic_risk.portfolio_copula import CorrelatedPortfolioSimulator
from models.systemic_risk.stress_testing import PortfolioStressTester
from research.benchmarks.ledger import BenchmarkLedger
from simulation.economic_shocks.shocks import MacroShockSpec
from simulation.financial_world.digital_twin import FinancialDigitalTwin


class MultiScaleIntelligenceBrief(BaseModel):
    """Structured multi-engine synthesis preserving independent assessments without black-box score fusion."""

    entity_id: str
    as_of: datetime
    micro_credit_assessment: EngineAssessment
    micro_fraud_indicator: dict[str, Any]
    meso_network_indicator: dict[str, Any]
    macro_stress_context: dict[str, Any]
    decision_priority: dict[str, Any]
    governance_status: dict[str, Any]
    created_case_id: str | None = None
    disclaimer: str = (
        "ASTRAEA multi-scale intelligence brief: every risk signal requires qualified human review; "
        "no autonomous adverse credit or criminal determination is issued."
    )


class ASTRAEAOrchestrator:
    """Coordinates ASTRAEA's 7 planes and 12 engines behind a single governed service facade."""

    def __init__(self, config: AstraeaConfig | None = None) -> None:
        self.cfg = config or AstraeaConfig.from_env()
        self.cfg.ensure_directories()

        self.audit = AuditLedger(self.cfg.audit_db_path)
        self.bench_ledger = BenchmarkLedger(self.cfg.benchmark_db_path)
        self.policy = PolicyEngine()
        self.registry = ModelRegistry(
            self.cfg.model_registry_db_path, audit_ledger=self.audit, policy_engine=self.policy
        )
        self.cases = CaseManagementStore(self.cfg.data_dir / "cases.sqlite", audit_ledger=self.audit)

        self.pit_ttc = PitTtcConverter(asset_correlation=0.18)
        self.ecl_calc = IFRS9ECLCalculator()
        self.decision_engine = DecisionOptimizationEngine(uncertainty_penalty_lambda=25.0)
        self.portfolio_sim = CorrelatedPortfolioSimulator(seed=42)
        self.stress_tester = PortfolioStressTester(asset_correlation=0.18, seed=42)
        self.clearing = EisenbergNoeClearingEngine()
        self.debtrank = DebtRankContagionModel()
        self.digital_twin = FinancialDigitalTwin(
            n_borrowers=220, n_businesses=30, n_banks=5, n_fraudsters=5
        )
        self._cached_network_payload: dict[str, Any] | None = None

    def get_global_overview(self) -> dict[str, Any]:
        """Global Risk Overview payload for Command Centre Workspace 1."""
        runs = self.bench_ledger.query()
        real_runs = [r for r in runs if not r.is_synthetic]
        chain_ok, chain_errors = self.audit.verify_chain()
        open_cases = [c for c in self.cases.list_cases(limit=100) if c.status in ("open", "in_review", "escalated")]

        latest_by_engine: dict[str, dict[str, Any]] = {}
        for r in runs:
            latest_by_engine[r.engine_id] = {
                "run_id": r.run_id,
                "model_name": r.model_name,
                "dataset_id": r.dataset_id,
                "is_synthetic": r.is_synthetic,
                "primary_metric": r.primary_metric_name,
                "value": round(r.primary_metric_value, 4),
                "ece": round(r.calibration_ece, 4) if r.calibration_ece is not None else None,
            }

        return {
            "programme": "ASTRAEA v0.1.0",
            "thesis": "Unified Temporal Financial Intelligence under Uncertainty",
            "engines_active": 12,
            "benchmark_runs_total": len(runs),
            "real_world_benchmark_runs": len(real_runs),
            "models_registered": self.registry.count(),
            "open_investigation_cases": len(open_cases),
            "audit_events": self.audit.count(),
            "audit_chain_intact": chain_ok,
            "audit_errors": chain_errors,
            "latest_engine_benchmarks": latest_by_engine,
        }

    def investigate_entity(
        self,
        entity_id: str,
        baseline_pd_ttc: float = 0.08,
        exposure_ead: float = 150_000.0,
        lgd: float = 0.50,
        days_past_due: int = 35,
        recent_delinquencies: list[int] | None = None,
        recent_utilizations: list[float] | None = None,
        fraud_score: float = 0.62,
        shared_device_peers: int = 3,
        circular_flow_detected: bool = True,
        macro_z: float = -1.25,
        open_case: bool = True,
        actor: str = "investigator",
    ) -> MultiScaleIntelligenceBrief:
        """Execute Section 9 multi-scale Micro -> Meso -> Macro -> Decision -> Governance workflow."""
        now = datetime.now(timezone.utc)
        pd_pit = float(self.pit_ttc.ttc_to_pit(baseline_pd_ttc, macro_z=macro_z))
        ecl = self.ecl_calc.compute_ecl(
            pd_pit_annual=pd_pit,
            pd_origination=baseline_pd_ttc * 0.6,
            lgd=lgd,
            ead=exposure_ead,
            days_past_due=days_past_due,
            pd_ttc_annual=baseline_pd_ttc,
        )
        ew = CreditRiskIntelligenceEngine.evaluate_early_warning(
            recent_delinquencies=recent_delinquencies or [0, 1, 2],
            recent_utilizations=recent_utilizations or [0.42, 0.64, 0.81],
            macro_stress_z=macro_z,
            distressed_counterparties=max(0, shared_device_peers - 1),
        )

        epi = round(abs(pd_pit - baseline_pd_ttc) * 0.5, 4)
        alea = round(float(np.sqrt(max(0.0, pd_pit * (1.0 - pd_pit)))), 4)
        credit_assess = EngineAssessment(
            engine_id="engine_03_credit_risk",
            scale=RiskScale.MICRO,
            entity_id=entity_id,
            as_of=now,
            point_estimate=round(pd_pit, 5),
            metric_name="pit_probability_of_default",
            uncertainty=UncertaintyEstimate(
                epistemic=epi,
                aleatoric=alea,
                total=round(float(np.sqrt(epi**2 + alea**2)), 4),
            ),
            recommendation=(
                DecisionRecommendation.PRIORITIZE_INVESTIGATION
                if ecl.ifrs9_stage >= 2 or ew.deterioration_score >= 0.5
                else DecisionRecommendation.MONITOR
            ),
            evidence={
                "pd_ttc": baseline_pd_ttc,
                "pd_pit": round(pd_pit, 5),
                "ifrs9_ecl": ecl.model_dump(),
                "early_warning": ew.model_dump(),
            },
            assumptions=["Vasicek PIT/TTC macro shift", "IFRS 9 SICR staging separated from Basel IRB capital"],
            requires_human_review=True,
        )

        # Policy guardrail: verify autonomous consequential action is strictly blocked without human review
        policy_auto_block = self.policy.evaluate_operational_decision(
            credit_assess, proposed_action="account_freeze", human_reviewed=False
        )

        cand = InvestigationCandidate(
            case_id=f"cand_{entity_id}",
            entity_id=entity_id,
            queue="aml_network" if circular_flow_detected else "fraud",
            risk_probability=float(np.clip(max(fraud_score, pd_pit), 0.01, 0.99)),
            expected_loss_exposure=exposure_ead * lgd,
            epistemic_uncertainty=epi,
            evidence_quality=0.90 if circular_flow_detected else 0.70,
            urgency=0.85 if days_past_due >= 30 else 0.50,
            investigation_cost=45.0 if circular_flow_detected else 25.0,
        )
        opt_res = self.decision_engine.prioritize_queue([cand], budget=200.0)

        created_case_id: str | None = None
        if open_case and (opt_res.n_selected > 0 or ecl.ifrs9_stage >= 2):
            case_rec = self.cases.create_case(
                entity_id=entity_id,
                trigger_engine="multi_scale_orchestrator",
                priority_score=float(np.clip(max(fraud_score, ew.deterioration_score), 0.0, 1.0)),
                risk_summary=(
                    f"IFRS 9 Stage {ecl.ifrs9_stage} (PIT PD={pd_pit:.1%}, ECL=${ecl.reported_ifrs9_ecl:,.0f}); "
                    f"Fraud={fraud_score:.1%}, SharedPeers={shared_device_peers}, CircularFlow={circular_flow_detected}"
                ),
                evidence={
                    "ecl": ecl.reported_ifrs9_ecl,
                    "expected_utility": opt_res.expected_net_utility,
                    "early_warning_flags": ew.flags,
                },
                actor=actor,
            )
            created_case_id = case_rec.case_id

        self.audit.append(
            actor=actor,
            action="orchestrator.investigate_entity",
            resource_type="financial_entity",
            resource_id=entity_id,
            details={
                "pd_pit": round(pd_pit, 5),
                "ifrs9_stage": ecl.ifrs9_stage,
                "fraud_score": fraud_score,
                "created_case_id": created_case_id,
            },
        )

        return MultiScaleIntelligenceBrief(
            entity_id=entity_id,
            as_of=now,
            micro_credit_assessment=credit_assess,
            micro_fraud_indicator={
                "fraud_probability": fraud_score,
                "status": "elevated_suspicious_activity" if fraud_score >= 0.5 else "normal_monitoring",
            },
            meso_network_indicator={
                "shared_device_peers": shared_device_peers,
                "circular_money_flow_indicator": circular_flow_detected,
                "disclaimer": "Investigative network lead only; does not establish criminal intent.",
            },
            macro_stress_context={
                "macro_stress_z": macro_z,
                "pd_uplift_ratio": round(pd_pit / max(1e-5, baseline_pd_ttc), 3),
            },
            decision_priority=opt_res.model_dump(),
            governance_status={
                "autonomous_freeze_policy_check": policy_auto_block.model_dump(),
                "human_review_required": True,
            },
            created_case_id=created_case_id,
        )

    def run_macro_stress_scenario(
        self,
        n_obligors: int = 500,
        mean_pd_ttc: float = 0.08,
        mean_ead: float = 50_000.0,
        lgd: float = 0.50,
        rate_shock_bps: float = 200.0,
        unemployment_shock_pct: float = 2.0,
        capital_ratio: float = 0.16,
    ) -> dict[str, Any]:
        rng = np.random.default_rng(42)
        pds = np.clip(rng.normal(mean_pd_ttc, mean_pd_ttc * 0.35, size=n_obligors), 0.005, 0.65)
        eads = rng.lognormal(mean=np.log(mean_ead), sigma=0.5, size=n_obligors)
        lgds = np.full(n_obligors, lgd, dtype=np.float64)

        macro_z = -(0.55 * unemployment_shock_pct + 0.25 * (rate_shock_bps / 100.0))
        base_t, _ = self.portfolio_sim.simulate(pds, lgds, eads, copula="t", n_simulations=2_000)
        stress_t = self.stress_tester.run_forward_stress(
            pds, lgds, eads, macro_z=macro_z, copula="t", correlation_override=0.26, n_simulations=2_000
        )
        cap_buffer = float(np.sum(eads) * capital_ratio)
        rev = self.stress_tester.reverse_stress_test(
            pds, lgds, eads, capital_buffer=cap_buffer, risk_measure="es_99", n_simulations=1_000
        )
        return {
            "implied_macro_z": round(macro_z, 4),
            "baseline_t_copula": base_t.model_dump(),
            "stressed_t_copula": stress_t.model_dump(),
            "reverse_stress": rev.model_dump(),
        }

    def run_contagion_scenario(self, shocked_liquid_assets_ratio: float = 0.20) -> dict[str, Any]:
        insts = [
            "MegaCorp_Borrower",
            "CoreBank_A",
            "CoreBank_B",
            "RegionalBank_C",
            "RegionalBank_D",
            "CreditFund_E",
            "Supplier_F",
            "ClearingHouse_G",
        ]
        L = np.array(
            [
                [0, 120, 90, 45, 0, 60, 50, 0],
                [0, 0, 80, 35, 30, 20, 0, 40],
                [0, 75, 0, 25, 40, 25, 0, 35],
                [0, 30, 25, 0, 20, 10, 0, 15],
                [0, 20, 35, 15, 0, 15, 0, 10],
                [0, 40, 30, 0, 10, 0, 0, 20],
                [0, 10, 0, 25, 15, 0, 0, 0],
                [0, 15, 15, 5, 5, 5, 0, 0],
            ],
            dtype=np.float64,
        )
        ext = np.array([200 * shocked_liquid_assets_ratio, 130, 125, 55, 50, 45, 25, 90], dtype=np.float64)
        equities = np.array([150, 160, 155, 70, 65, 60, 40, 120], dtype=np.float64)
        clr = self.clearing.clear(insts, L, ext)
        dr = self.debtrank.rank_systemic_importance(insts, L.T, equities)
        return {
            "eisenberg_noe": clr.model_dump(),
            "debtrank_ranking": [r.model_dump() for r in dr],
        }

    def run_digital_twin_scenario(
        self,
        rate_hike_pct: float = 2.5,
        unemployment_jump_pct: float = 3.0,
        demand_contraction_pct: float = 0.20,
        n_steps: int = 12,
        seed: int = 42,
    ) -> dict[str, Any]:
        shock = MacroShockSpec(
            name="custom_recession_scenario",
            shock_start_step=4,
            shock_duration_steps=5,
            rate_hike_pct=rate_hike_pct,
            unemployment_jump_pct=unemployment_jump_pct,
            demand_contraction_pct=demand_contraction_pct,
        )
        comp, worlds = self.digital_twin.compare_counterfactual_worlds(shock, n_steps=n_steps, seed=seed)
        return {
            "counterfactual_comparison": comp.model_dump(),
            "baseline_milp": worlds["baseline_milp"].model_dump(exclude={"macro_path"}),
            "stress_milp": worlds["stress_milp"].model_dump(exclude={"macro_path"}),
            "stress_score_only": worlds["stress_score_only"].model_dump(exclude={"macro_path"}),
        }

    def get_network_graph_payload(self) -> dict[str, Any]:
        """Return interactive D3.js financial network explorer payload with highlighted crime rings."""
        if self._cached_network_payload is not None:
            return self._cached_network_payload

        world = generate_synthetic_financial_world(
            seed=42, n_customers=45, n_merchants=8, n_days=18, n_fraud_rings=3, ring_size=4
        )
        as_of = world.transactions[-1].provenance.event_timestamp
        tgraph = TemporalFinancialGraph.from_canonical(world.accounts, world.transactions, world.counterparties)
        flow = TemporalMoneyFlowAnalyzer().analyze(world.transactions, as_of=as_of)
        comms = detect_suspicious_communities(tgraph, as_of=as_of, money_flow=flow, seed=42)
        hl = set(flow.flagged_accounts)
        d3 = tgraph.export_d3_json(as_of=as_of, highlight_nodes=hl, edge_types={"transfer", "uses_device"}, max_edges=180)
        self._cached_network_payload = {
            "d3_graph": d3,
            "circular_flows_detected": len(flow.circular_flows),
            "layering_accounts": len(flow.layering_accounts),
            "structuring_bursts": len(flow.structuring_bursts),
            "top_suspicious_communities": [c.model_dump() for c in comms[:5]],
        }
        return self._cached_network_payload
