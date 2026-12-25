"""Scientific tests for Phase 3 — Engine 02 Financial Crime Network Intelligence."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from data.synthetic_generation.world_generator import generate_synthetic_financial_world
from knowledge.graph_features.extractor import extract_graph_features_as_of
from knowledge.temporal_graph.graph import TemporalFinancialGraph
from models.crime_network.communities import detect_suspicious_communities
from models.crime_network.engine import CrimeNetworkEngine
from models.crime_network.money_flow import TemporalMoneyFlowAnalyzer


@pytest.mark.scientific
def test_temporal_graph_strict_as_of_causality_and_d3_export() -> None:
    world = generate_synthetic_financial_world(
        seed=11, n_customers=50, n_merchants=10, n_days=20, n_fraud_rings=3, ring_size=4
    )
    tgraph = TemporalFinancialGraph.from_canonical(
        accounts=world.accounts,
        transactions=world.transactions,
        counterparties=world.counterparties,
    )
    mid_ts = world.transactions[len(world.transactions) // 2].provenance.event_timestamp
    snap = tgraph.snapshot_as_of(mid_ts)
    mid_epoch = mid_ts.timestamp()

    # Zero future edges permitted
    for _, _, d in snap.edges(data=True):
        assert float(d["event_ts"]) <= mid_epoch

    d3 = tgraph.export_d3_json(as_of=mid_ts, max_edges=100)
    assert len(d3["nodes"]) > 0
    assert len(d3["links"]) > 0


@pytest.mark.scientific
def test_money_flow_and_community_discovery_recover_fraud_rings() -> None:
    world = generate_synthetic_financial_world(
        seed=42, n_customers=90, n_merchants=12, n_days=28, n_fraud_rings=4, ring_size=4
    )
    as_of = world.transactions[-1].provenance.event_timestamp
    flow_report = TemporalMoneyFlowAnalyzer().analyze(world.transactions, as_of=as_of)

    assert len(flow_report.circular_flows) >= 4
    assert len(flow_report.structuring_bursts) >= 1
    assert len(flow_report.layering_accounts) >= 4

    tgraph = TemporalFinancialGraph.from_canonical(
        accounts=world.accounts,
        transactions=world.transactions,
        counterparties=world.counterparties,
    )
    communities = detect_suspicious_communities(tgraph, as_of=as_of, money_flow=flow_report, seed=42)
    assert len(communities) > 0
    assert communities[0].anomaly_score >= 0.45


@pytest.mark.scientific
def test_phase3_pyg_crime_network_engine_oot_inductive_discovery() -> None:
    world = generate_synthetic_financial_world(
        seed=42, n_customers=100, n_merchants=15, n_days=30, n_fraud_rings=5, ring_size=4
    )
    tgraph = TemporalFinancialGraph.from_canonical(
        accounts=world.accounts,
        transactions=world.transactions,
        counterparties=world.counterparties,
    )
    tx_ts = [t.provenance.event_timestamp for t in world.transactions]
    train_cutoff = tx_ts[int(len(tx_ts) * 0.6)]
    test_as_of = tx_ts[-1]

    ordered_accts = sorted(a.account_id for a in world.accounts)
    acct_to_ent = {a.account_id: a.entity_id for a in world.accounts}
    node_labels = np.array(
        [1 if acct_to_ent[a] in world.ground_truth_illicit_entities else 0 for a in ordered_accts],
        dtype=np.int64,
    )

    # Inductive node split: train on 60% nodes at train_cutoff, evaluate unseen 40% nodes at test_as_of
    rng = np.random.default_rng(42)
    pos = np.where(node_labels == 1)[0]
    neg = np.where(node_labels == 0)[0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    train_mask = np.zeros(len(ordered_accts), dtype=bool)
    train_mask[pos[: int(len(pos) * 0.6)]] = True
    train_mask[neg[: int(len(neg) * 0.6)]] = True
    eval_mask = ~train_mask

    train_snap = extract_graph_features_as_of(tgraph, as_of=train_cutoff, account_ids=ordered_accts)
    engine = CrimeNetworkEngine(seed=42, epochs=50)
    engine.fit(train_snap, node_labels, train_mask)

    test_snap, ens, epi, comps, flow_report, communities = engine.investigate_network(
        graph=tgraph,
        transactions=world.transactions,
        as_of=test_as_of,
        account_ids=ordered_accts,
    )

    assert set(comps.keys()) == {"pyg_graphsage", "pyg_gatv2", "pyg_temporal_graph_net"}
    report = engine.evaluate_network_discovery(
        model_name="engine_02_ensemble",
        account_ids=test_snap.account_ids,
        y_true_nodes=node_labels,
        y_scores=ens,
        eval_mask=eval_mask,
        fraud_ring_members=world.fraud_ring_members,
        communities=communities,
        flow_report=flow_report,
        transactions=world.transactions,
        as_of=test_as_of,
        k=20,
    )

    assert report.node_pr_auc > 0.70
    assert report.node_roc_auc > 0.85
    assert report.ring_discovery_recall >= 0.80
    assert report.circular_flows_detected >= 4

    # Governed assessment for a flagged ring account
    sample_ring_acct = next(iter(world.fraud_ring_members.values()))[0]
    assessment = engine.assess(
        entity_id=sample_ring_acct,
        as_of=test_as_of,
        context={
            "graph_snapshot": test_snap,
            "ensemble_scores": ens,
            "epistemic_scores": epi,
            "money_flow_report": flow_report,
            "communities": communities,
        },
    )
    assert assessment.engine_id == "engine_02_crime_network"
    assert assessment.requires_human_review is True
    assert assessment.point_estimate > 0.5
