"""Community detection and coordinated subgraph anomaly discovery (Engine 02)."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime

import networkx as nx
import numpy as np
from pydantic import BaseModel, Field

from knowledge.temporal_graph.graph import TemporalFinancialGraph
from models.crime_network.money_flow import MoneyFlowReport


class SuspiciousSubgraph(BaseModel):
    """Ranked community/subgraph candidate flagged for human financial crime investigation."""

    community_id: str
    member_accounts: list[str]
    size: int
    internal_density: float
    shared_device_links: int
    shared_ip_links: int
    circular_flow_overlap: int
    temporal_sync_score: float
    anomaly_score: float = Field(..., ge=0.0, le=1.0)
    evidence_summary: list[str] = Field(default_factory=list)


def detect_suspicious_communities(
    graph: TemporalFinancialGraph,
    as_of: datetime,
    money_flow: MoneyFlowReport | None = None,
    min_community_size: int = 3,
    seed: int = 42,
) -> list[SuspiciousSubgraph]:
    """Detect coordinated account communities via weighted Louvain + multi-signal subgraph scoring."""
    snap = graph.snapshot_as_of(as_of)

    # Project heterogeneous graph onto weighted account-to-account interaction graph
    proj = nx.Graph()
    accounts = [n for n, d in snap.nodes(data=True) if d.get("node_type") == "account"]
    proj.add_nodes_from(accounts)

    dev_members: dict[str, set[str]] = defaultdict(set)
    ip_members: dict[str, set[str]] = defaultdict(set)
    pair_timestamps: dict[tuple[str, str], list[float]] = defaultdict(list)

    for u, v, d in snap.edges(data=True):
        et = d.get("edge_type")
        if et == "uses_device" and u in proj:
            dev_members[v].add(u)
        elif et == "uses_ip" and u in proj:
            ip_members[v].add(u)
        elif et == "transfer" and u in proj and v in proj and u != v:
            w = 1.0 + np.log1p(float(d.get("amount", 0.0))) / 5.0
            if proj.has_edge(u, v):
                proj[u][v]["weight"] += w
                proj[u][v]["transfer_count"] += 1
            else:
                proj.add_edge(u, v, weight=w, transfer_count=1, shared_dev=0, shared_ip=0)
            pair_key = (min(u, v), max(u, v))
            pair_timestamps[pair_key].append(float(d.get("event_ts", 0.0)))

    # Add strong relational weight for shared devices & shared IPs
    for dev, members in dev_members.items():
        if len(members) > 1:
            mlist = sorted(members)
            for i in range(len(mlist)):
                for j in range(i + 1, len(mlist)):
                    u, v = mlist[i], mlist[j]
                    if proj.has_edge(u, v):
                        proj[u][v]["weight"] += 8.0
                        proj[u][v]["shared_dev"] += 1
                    else:
                        proj.add_edge(u, v, weight=8.0, transfer_count=0, shared_dev=1, shared_ip=0)

    for ip, members in ip_members.items():
        if len(members) > 1:
            mlist = sorted(members)
            for i in range(len(mlist)):
                for j in range(i + 1, len(mlist)):
                    u, v = mlist[i], mlist[j]
                    if proj.has_edge(u, v):
                        proj[u][v]["weight"] += 5.0
                        proj[u][v]["shared_ip"] += 1
                    else:
                        proj.add_edge(u, v, weight=5.0, transfer_count=0, shared_dev=0, shared_ip=1)

    if proj.number_of_edges() == 0:
        return []

    communities = nx.community.louvain_communities(proj, weight="weight", resolution=1.4, seed=seed)
    cycle_accts = {a for cf in (money_flow.circular_flows if money_flow else []) for a in cf.cycle_accounts}

    results: list[SuspiciousSubgraph] = []
    for idx, comm in enumerate(communities):
        if len(comm) < min_community_size:
            continue
        members = sorted(comm)
        sub = proj.subgraph(members)
        density = float(nx.density(sub))
        shared_dev_links = sum(int(d.get("shared_dev", 0)) for _, _, d in sub.edges(data=True))
        shared_ip_links = sum(int(d.get("shared_ip", 0)) for _, _, d in sub.edges(data=True))
        cycle_overlap = sum(1 for m in members if m in cycle_accts)

        # Temporal synchronization: fraction of internal transfer gaps <= 1 hour
        internal_ts: list[float] = []
        for u, v in sub.edges():
            pair_key = (min(u, v), max(u, v))
            internal_ts.extend(pair_timestamps.get(pair_key, []))
        internal_ts.sort()
        if len(internal_ts) >= 2:
            gaps = np.diff(internal_ts)
            sync_score = float(np.mean(gaps <= 3600.0))
        else:
            sync_score = 0.0

        dev_signal = min(1.0, shared_dev_links / max(1.0, len(members)))
        ip_signal = min(1.0, shared_ip_links / max(1.0, len(members)))
        cycle_signal = min(1.0, cycle_overlap / max(1.0, len(members)))

        # Composite bounded investigative anomaly score
        raw_score = (
            0.35 * dev_signal
            + 0.20 * ip_signal
            + 0.25 * cycle_signal
            + 0.10 * density
            + 0.10 * sync_score
        )
        anomaly_score = float(np.clip(raw_score, 0.0, 1.0))

        evidence: list[str] = []
        if shared_dev_links > 0:
            evidence.append(f"{shared_dev_links} shared-device links across {len(members)} accounts")
        if shared_ip_links > 0:
            evidence.append(f"{shared_ip_links} shared-IP links")
        if cycle_overlap > 0:
            evidence.append(f"{cycle_overlap} accounts participate in time-respecting circular flows")
        if sync_score >= 0.4:
            evidence.append(f"High temporal burst synchronization ({sync_score:.2f})")

        results.append(
            SuspiciousSubgraph(
                community_id=f"comm_{idx:03d}",
                member_accounts=members,
                size=len(members),
                internal_density=round(density, 4),
                shared_device_links=shared_dev_links,
                shared_ip_links=shared_ip_links,
                circular_flow_overlap=cycle_overlap,
                temporal_sync_score=round(sync_score, 4),
                anomaly_score=round(anomaly_score, 4),
                evidence_summary=evidence,
            )
        )

    results.sort(key=lambda c: (-c.anomaly_score, -c.size))
    return results
