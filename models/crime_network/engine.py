"""Engine 02 — Financial Crime Network Intelligence Engine (Meso-Scale Graph AI)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Sequence

import numpy as np
from pydantic import BaseModel, Field

from astraea.interfaces import (
    DecisionRecommendation,
    EngineAssessment,
    RiskScale,
    UncertaintyEstimate,
)
from data.contracts.entities import Transaction
from knowledge.graph_features.extractor import GraphFeatureSnapshot, extract_graph_features_as_of
from knowledge.temporal_graph.graph import TemporalFinancialGraph
from models.crime_network.communities import SuspiciousSubgraph, detect_suspicious_communities
from models.crime_network.gnn import (
    GATFraudDetector,
    GraphSAGEFraudDetector,
    TemporalGraphNetworkDetector,
)
from models.crime_network.money_flow import MoneyFlowReport, TemporalMoneyFlowAnalyzer
from models.fraud.metrics import pr_auc_score, recall_at_k, safe_roc_auc
from research.benchmarks.statistics import CalibrationReport, calibration_diagnostics


class NetworkEvaluationReport(BaseModel):
    """Meso-scale evaluation metrics for Engine 02 (PR-AUC, ring/network recall, lead time)."""

    model_name: str
    node_pr_auc: float
    node_roc_auc: float
    recall_at_k: float
    ring_discovery_recall: float
    mean_detection_lead_time_hours: float
    calibration: CalibrationReport
    flagged_subgraphs_count: int
    circular_flows_detected: int


class CrimeNetworkEngine:
    """Engine 02: Reconstructs heterogeneous temporal networks & discovers coordinated crime rings."""

    engine_id: str = "engine_02_crime_network"
    scale: RiskScale = RiskScale.MESO

    def __init__(self, seed: int = 42, epochs: int = 60) -> None:
        self.seed = seed
        self.sage = GraphSAGEFraudDetector(epochs=epochs, seed=seed)
        self.gat = GATFraudDetector(epochs=epochs, seed=seed)
        self.tgn = TemporalGraphNetworkDetector(epochs=epochs, seed=seed)
        self.flow_analyzer = TemporalMoneyFlowAnalyzer()
        self._fitted = False

    def fit(
        self,
        train_snap: GraphFeatureSnapshot,
        node_labels: np.ndarray,
        train_mask: np.ndarray,
    ) -> CrimeNetworkEngine:
        self.sage.fit(train_snap, node_labels, train_mask)
        self.gat.fit(train_snap, node_labels, train_mask)
        self.tgn.fit(train_snap, node_labels, train_mask)
        self._fitted = True
        return self

    def predict_node_risks(
        self,
        snap: GraphFeatureSnapshot,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        if not self._fitted:
            raise RuntimeError("CrimeNetworkEngine must be fitted before prediction.")
        p_sage = self.sage.predict_proba(snap)
        p_gat = self.gat.predict_proba(snap)
        p_tgn = self.tgn.predict_proba(snap)

        stack = np.vstack([p_sage, p_gat, p_tgn])
        ensemble = np.clip(0.25 * p_sage + 0.30 * p_gat + 0.45 * p_tgn, 0.0, 1.0)
        epistemic = np.std(stack, axis=0)
        return ensemble, epistemic, {
            "pyg_graphsage": p_sage,
            "pyg_gatv2": p_gat,
            "pyg_temporal_graph_net": p_tgn,
        }

    def investigate_network(
        self,
        graph: TemporalFinancialGraph,
        transactions: Sequence[Transaction],
        as_of: datetime,
        account_ids: list[str] | None = None,
    ) -> tuple[
        GraphFeatureSnapshot,
        np.ndarray,
        np.ndarray,
        dict[str, np.ndarray],
        MoneyFlowReport,
        list[SuspiciousSubgraph],
    ]:
        """Run full meso-scale temporal network investigation strictly <= as_of."""
        snap = extract_graph_features_as_of(graph, as_of=as_of, account_ids=account_ids)
        ens, epi, comps = self.predict_node_risks(snap)
        flow_report = self.flow_analyzer.analyze(transactions, as_of=as_of)
        communities = detect_suspicious_communities(graph, as_of=as_of, money_flow=flow_report, seed=self.seed)
        return snap, ens, epi, comps, flow_report, communities

    def assess(
        self,
        entity_id: str,
        as_of: datetime,
        context: dict[str, Any],
    ) -> EngineAssessment:
        """IntelligenceEngine protocol adapter assessing an account/entity's network risk."""
        snap: GraphFeatureSnapshot = context["graph_snapshot"]
        ens: np.ndarray = context["ensemble_scores"]
        epi: np.ndarray = context["epistemic_scores"]
        flow_report: MoneyFlowReport | None = context.get("money_flow_report")
        communities: list[SuspiciousSubgraph] = context.get("communities", [])

        idx = snap.account_to_idx[entity_id]
        p = float(ens[idx])
        ep = float(epi[idx])
        al = float(np.sqrt(max(0.0, p * (1.0 - p))))
        tot = float(np.sqrt(ep**2 + al**2))

        in_flow_flag = bool(flow_report and entity_id in flow_report.flagged_accounts)
        member_comms = [c for c in communities if entity_id in c.member_accounts]
        top_comm_score = max((c.anomaly_score for c in member_comms), default=0.0)

        abstained = ep >= 0.25
        if abstained:
            rec = DecisionRecommendation.ABSTAIN_INSUFFICIENT_EVIDENCE
        elif p >= 0.55 or (in_flow_flag and top_comm_score >= 0.4):
            rec = DecisionRecommendation.PRIORITIZE_INVESTIGATION
        else:
            rec = DecisionRecommendation.MONITOR

        return EngineAssessment(
            engine_id=self.engine_id,
            scale=self.scale,
            entity_id=entity_id,
            as_of=as_of,
            point_estimate=p,
            metric_name="network_illicit_risk_probability",
            uncertainty=UncertaintyEstimate(
                epistemic=ep,
                aleatoric=al,
                total=tot,
                abstained=abstained,
                abstention_reason=f"High GNN ensemble disagreement ({ep:.3f})" if abstained else None,
            ),
            recommendation=rec,
            evidence={
                "flagged_by_money_flow": in_flow_flag,
                "community_ids": [c.community_id for c in member_comms],
                "max_community_anomaly_score": top_comm_score,
            },
            assumptions=[
                "Strict point-in-time temporal graph snapshot (all edges <= as_of)",
                "Network indicators represent investigative leads, not proof of criminal intent",
            ],
            requires_human_review=True,
        )

    @staticmethod
    def evaluate_network_discovery(
        model_name: str,
        account_ids: list[str],
        y_true_nodes: np.ndarray,
        y_scores: np.ndarray,
        eval_mask: np.ndarray,
        fraud_ring_members: dict[str, list[str]],
        communities: list[SuspiciousSubgraph],
        flow_report: MoneyFlowReport,
        transactions: Sequence[Transaction],
        as_of: datetime,
        k: int = 25,
    ) -> NetworkEvaluationReport:
        """Compute node PR-AUC, ring discovery recall, and early detection lead time."""
        yt = y_true_nodes[eval_mask]
        ys = np.clip(y_scores[eval_mask], 0.0, 1.0)
        cal = calibration_diagnostics(yt, ys, n_bins=8)

        # Ring discovery recall: fraction of ground-truth rings where >=50% members are surfaced
        # in top-K GNN nodes, top suspicious communities, or money-flow alerts
        top_k_accts = {account_ids[i] for i in np.argsort(-y_scores)[: min(k, len(account_ids))]}
        top_comm_accts = {
            a for c in communities if c.anomaly_score >= 0.35 for a in c.member_accounts
        }
        surfaced = top_k_accts | top_comm_accts | set(flow_report.flagged_accounts)

        rings_found = 0
        for members in fraud_ring_members.values():
            if not members:
                continue
            hit_ratio = sum(1 for m in members if m in surfaced) / len(members)
            if hit_ratio >= 0.5:
                rings_found += 1
        ring_recall = rings_found / max(1, len(fraud_ring_members))

        # Detection lead time: hours between earliest circular-flow/flag timestamp and `as_of`
        lead_hours: list[float] = []
        for cf in flow_report.circular_flows:
            lead_hours.append(max(0.0, (as_of - cf.end_timestamp).total_seconds() / 3600.0))
        mean_lead = float(np.mean(lead_hours)) if lead_hours else 0.0

        return NetworkEvaluationReport(
            model_name=model_name,
            node_pr_auc=pr_auc_score(yt, ys),
            node_roc_auc=safe_roc_auc(yt, ys),
            recall_at_k=recall_at_k(yt, ys, min(k, len(yt))),
            ring_discovery_recall=float(ring_recall),
            mean_detection_lead_time_hours=round(mean_lead, 2),
            calibration=cal,
            flagged_subgraphs_count=sum(1 for c in communities if c.anomaly_score >= 0.35),
            circular_flows_detected=len(flow_report.circular_flows),
        )
