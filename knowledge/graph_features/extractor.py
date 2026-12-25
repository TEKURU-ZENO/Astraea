"""Point-in-time structural and shared-infrastructure graph feature extraction."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime

import networkx as nx
import numpy as np

from knowledge.temporal_graph.graph import TemporalFinancialGraph

GRAPH_NODE_FEATURE_NAMES: tuple[str, ...] = (
    "out_tx_count_log",
    "in_tx_count_log",
    "out_volume_log",
    "in_volume_log",
    "pass_through_ratio",
    "unique_out_neighbors",
    "unique_in_neighbors",
    "shared_device_peer_count",
    "shared_ip_peer_count",
    "wire_tx_ratio",
    "cross_border_ratio",
    "night_tx_ratio",
    "clustering_coeff",
    "pagerank_scaled",
)


@dataclass
class GraphFeatureSnapshot:
    """Strictly point-in-time account-level node feature matrix and temporal edge index."""

    as_of: datetime
    account_ids: list[str]
    account_to_idx: dict[str, int]
    node_features: np.ndarray
    edge_index: np.ndarray  # shape (2, E)
    edge_timestamps: np.ndarray  # shape (E,)
    edge_amounts: np.ndarray  # shape (E,)
    feature_names: tuple[str, ...] = GRAPH_NODE_FEATURE_NAMES


def extract_graph_features_as_of(
    graph: TemporalFinancialGraph,
    as_of: datetime,
    account_ids: list[str] | None = None,
) -> GraphFeatureSnapshot:
    """Extract point-in-time account node features and directed transfer edges <= as_of."""
    snap = graph.snapshot_as_of(as_of)

    if account_ids is None:
        accounts = sorted(
            n for n, d in snap.nodes(data=True) if d.get("node_type") == "account"
        )
    else:
        accounts = list(account_ids)

    acct_to_idx = {a: i for i, a in enumerate(accounts)}
    n_nodes = len(accounts)

    # Shared device & IP peer maps strictly up to as_of
    dev_to_accts: dict[str, set[str]] = defaultdict(set)
    ip_to_accts: dict[str, set[str]] = defaultdict(set)
    acct_devs: dict[str, set[str]] = defaultdict(set)
    acct_ips: dict[str, set[str]] = defaultdict(set)

    out_cnt = np.zeros(n_nodes, dtype=np.float64)
    in_cnt = np.zeros(n_nodes, dtype=np.float64)
    out_vol = np.zeros(n_nodes, dtype=np.float64)
    in_vol = np.zeros(n_nodes, dtype=np.float64)
    wire_cnt = np.zeros(n_nodes, dtype=np.float64)
    xborder_cnt = np.zeros(n_nodes, dtype=np.float64)
    night_cnt = np.zeros(n_nodes, dtype=np.float64)
    out_nbrs: list[set[int]] = [set() for _ in range(n_nodes)]
    in_nbrs: list[set[int]] = [set() for _ in range(n_nodes)]

    src_edges: list[int] = []
    dst_edges: list[int] = []
    edge_ts: list[float] = []
    edge_amts: list[float] = []

    transfer_simple = nx.DiGraph()
    transfer_simple.add_nodes_from(range(n_nodes))

    for u, v, d in snap.edges(data=True):
        et = d.get("edge_type")
        if et == "uses_device" and u in acct_to_idx:
            dev_to_accts[v].add(u)
            acct_devs[u].add(v)
        elif et == "uses_ip" and u in acct_to_idx:
            ip_to_accts[v].add(u)
            acct_ips[u].add(v)
        elif et == "transfer" and u in acct_to_idx and v in acct_to_idx:
            ui, vi = acct_to_idx[u], acct_to_idx[v]
            amt = float(d.get("amount", 0.0))
            ts_val = float(d.get("event_ts", 0.0))
            out_cnt[ui] += 1.0
            in_cnt[vi] += 1.0
            out_vol[ui] += amt
            in_vol[vi] += amt
            out_nbrs[ui].add(vi)
            in_nbrs[vi].add(ui)
            if d.get("channel") == "wire":
                wire_cnt[ui] += 1.0
            if d.get("geo_country", "US") != "US":
                xborder_cnt[ui] += 1.0
            hour = datetime.fromtimestamp(ts_val, tz=as_of.tzinfo).hour
            if hour < 6 or hour >= 23:
                night_cnt[ui] += 1.0

            src_edges.append(ui)
            dst_edges.append(vi)
            edge_ts.append(ts_val)
            edge_amts.append(amt)

            if transfer_simple.has_edge(ui, vi):
                transfer_simple[ui][vi]["weight"] += amt
            else:
                transfer_simple.add_edge(ui, vi, weight=amt)

    # Also include undirected shared-device co-membership edges for GNN message passing
    for dev, members in dev_to_accts.items():
        if len(members) > 1:
            sorted_m = sorted(members)
            for i in range(len(sorted_m)):
                for j in range(i + 1, len(sorted_m)):
                    ui, vi = acct_to_idx[sorted_m[i]], acct_to_idx[sorted_m[j]]
                    for a_i, b_i in ((ui, vi), (vi, ui)):
                        src_edges.append(a_i)
                        dst_edges.append(b_i)
                        edge_ts.append(as_of.timestamp())
                        edge_amts.append(0.0)

    undir_simple = transfer_simple.to_undirected()
    clustering = nx.clustering(undir_simple)
    try:
        pr = nx.pagerank(transfer_simple, weight="weight", max_iter=60) if transfer_simple.number_of_edges() > 0 else {i: 1.0 / max(1, n_nodes) for i in range(n_nodes)}
    except Exception:
        pr = {i: 1.0 / max(1, n_nodes) for i in range(n_nodes)}

    X = np.zeros((n_nodes, len(GRAPH_NODE_FEATURE_NAMES)), dtype=np.float32)
    for i, acct in enumerate(accounts):
        dev_peers = set()
        for dev in acct_devs[acct]:
            dev_peers |= dev_to_accts[dev]
        dev_peers.discard(acct)

        ip_peers = set()
        for ip in acct_ips[acct]:
            ip_peers |= ip_to_accts[ip]
        ip_peers.discard(acct)

        pass_through = out_vol[i] / (in_vol[i] + 100.0) if in_vol[i] > 0 else 0.0
        denom = max(1.0, out_cnt[i])
        X[i] = [
            np.log1p(out_cnt[i]),
            np.log1p(in_cnt[i]),
            np.log1p(out_vol[i]),
            np.log1p(in_vol[i]),
            min(20.0, pass_through),
            float(len(out_nbrs[i])),
            float(len(in_nbrs[i])),
            float(len(dev_peers)),
            float(len(ip_peers)),
            wire_cnt[i] / denom,
            xborder_cnt[i] / denom,
            night_cnt[i] / denom,
            float(clustering.get(i, 0.0)),
            float(pr.get(i, 0.0)) * n_nodes,
        ]

    edge_index = (
        np.array([src_edges, dst_edges], dtype=np.int64)
        if src_edges
        else np.zeros((2, 0), dtype=np.int64)
    )
    return GraphFeatureSnapshot(
        as_of=as_of,
        account_ids=accounts,
        account_to_idx=acct_to_idx,
        node_features=X,
        edge_index=edge_index,
        edge_timestamps=np.asarray(edge_ts, dtype=np.float64),
        edge_amounts=np.asarray(edge_amts, dtype=np.float64),
    )
