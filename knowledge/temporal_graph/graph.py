"""Heterogeneous Temporal Financial Graph Store (P2 Knowledge Plane / Phase 3)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Sequence

import networkx as nx

from data.contracts.entities import Account, Counterparty, Transaction


def _to_epoch(ts: datetime) -> float:
    dt = ts if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc)
    return dt.timestamp()


class TemporalFinancialGraph:
    """Heterogeneous temporal multigraph implementing astraea.interfaces.GraphStore.

    Node types: account, entity, merchant, device, ip_address, institution.
    Edge types: transfer, uses_device, uses_ip, owned_by, shared_device, supplier, etc.
    Every query takes an explicit `as_of` cutoff to prevent temporal lookahead leakage.
    """

    def __init__(self) -> None:
        self._g: nx.MultiDiGraph = nx.MultiDiGraph()

    @property
    def raw_graph(self) -> nx.MultiDiGraph:
        return self._g

    def add_entity(self, entity_id: str, node_type: str, attributes: dict[str, Any] | None = None) -> None:
        attrs = dict(attributes or {})
        attrs["node_type"] = node_type
        if self._g.has_node(entity_id):
            self._g.nodes[entity_id].update(attrs)
        else:
            self._g.add_node(entity_id, **attrs)

    def add_interaction(
        self,
        source_id: str,
        target_id: str,
        edge_type: str,
        event_timestamp: datetime,
        attributes: dict[str, Any] | None = None,
    ) -> None:
        attrs = dict(attributes or {})
        attrs["edge_type"] = edge_type
        attrs["event_ts"] = _to_epoch(event_timestamp)
        attrs["event_timestamp_iso"] = event_timestamp.isoformat()
        self._g.add_edge(source_id, target_id, **attrs)

    @classmethod
    def from_canonical(
        cls,
        accounts: Sequence[Account],
        transactions: Sequence[Transaction],
        counterparties: Sequence[Counterparty] | None = None,
    ) -> TemporalFinancialGraph:
        graph = cls()
        for acct in accounts:
            graph.add_entity(
                acct.account_id,
                node_type="account",
                attributes={
                    "entity_id": acct.entity_id,
                    "account_type": acct.account_type,
                    "institution_id": acct.institution_id,
                },
            )
            graph.add_entity(acct.entity_id, node_type="entity")
            graph.add_interaction(
                acct.account_id,
                acct.entity_id,
                edge_type="owned_by",
                event_timestamp=acct.opened_at,
            )

        for tx in transactions:
            ts = tx.provenance.event_timestamp
            if not graph._g.has_node(tx.source_account_id):
                graph.add_entity(tx.source_account_id, node_type="account", attributes={"entity_id": tx.source_entity_id})
            if not graph._g.has_node(tx.target_account_id):
                graph.add_entity(tx.target_account_id, node_type="account", attributes={"entity_id": tx.target_entity_id})

            graph.add_interaction(
                tx.source_account_id,
                tx.target_account_id,
                edge_type="transfer",
                event_timestamp=ts,
                attributes={
                    "transaction_id": tx.transaction_id,
                    "amount": float(tx.amount),
                    "channel": tx.channel,
                    "geo_country": tx.geo_country,
                    "is_fraud_label": tx.is_fraud_label,
                },
            )
            if tx.device_id:
                dev_node = f"device::{tx.device_id}"
                graph.add_entity(dev_node, node_type="device", attributes={"device_id": tx.device_id})
                graph.add_interaction(tx.source_account_id, dev_node, edge_type="uses_device", event_timestamp=ts)
            if tx.ip_hash:
                ip_node = f"ip::{tx.ip_hash}"
                graph.add_entity(ip_node, node_type="ip_address", attributes={"ip_hash": tx.ip_hash})
                graph.add_interaction(tx.source_account_id, ip_node, edge_type="uses_ip", event_timestamp=ts)

        for cp in counterparties or []:
            graph.add_entity(cp.source_entity_id, node_type="entity")
            graph.add_entity(cp.target_entity_id, node_type="entity")
            graph.add_interaction(
                cp.source_entity_id,
                cp.target_entity_id,
                edge_type=cp.relationship_type,
                event_timestamp=cp.provenance.event_timestamp,
                attributes={"exposure_amount": float(cp.exposure_amount)},
            )
        return graph

    def snapshot_as_of(
        self,
        as_of: datetime,
        edge_types: set[str] | None = None,
    ) -> nx.MultiDiGraph:
        """Return a strictly point-in-time MultiDiGraph containing only edges with event_ts <= as_of."""
        cutoff = _to_epoch(as_of)
        sub = nx.MultiDiGraph()
        for n, data in self._g.nodes(data=True):
            sub.add_node(n, **data)
        for u, v, data in self._g.edges(data=True):
            if float(data.get("event_ts", 0.0)) > cutoff:
                continue
            if edge_types is not None and data.get("edge_type") not in edge_types:
                continue
            sub.add_edge(u, v, **data)
        return sub

    def neighborhood_as_of(
        self,
        entity_id: str,
        as_of: datetime,
        hops: int = 1,
    ) -> dict[str, Any]:
        """Extract k-hop temporal ego-network strictly up to `as_of`."""
        snap = self.snapshot_as_of(as_of)
        if not snap.has_node(entity_id):
            return {"center": entity_id, "nodes": [], "edges": []}
        undir = snap.to_undirected()
        lengths = nx.single_source_shortest_path_length(undir, entity_id, cutoff=hops)
        sub = snap.subgraph(lengths.keys())
        return {
            "center": entity_id,
            "nodes": [{"id": n, **sub.nodes[n]} for n in sub.nodes()],
            "edges": [
                {"source": u, "target": v, **d}
                for u, v, d in sub.edges(data=True)
            ],
        }

    def export_d3_json(
        self,
        as_of: datetime,
        highlight_nodes: set[str] | None = None,
        edge_types: set[str] | None = None,
        max_edges: int = 500,
    ) -> dict[str, Any]:
        """Export D3.js-compatible node-link JSON for the Financial Network Explorer UI."""
        snap = self.snapshot_as_of(as_of, edge_types=edge_types)
        hl = highlight_nodes or set()

        # Aggregate parallel edges into summary links for interactive visualization
        agg: dict[tuple[str, str, str], dict[str, Any]] = {}
        for u, v, d in snap.edges(data=True):
            et = str(d.get("edge_type", "link"))
            key = (u, v, et)
            if key not in agg:
                agg[key] = {
                    "source": u,
                    "target": v,
                    "edge_type": et,
                    "count": 0,
                    "total_amount": 0.0,
                    "last_ts": float(d.get("event_ts", 0.0)),
                }
            agg[key]["count"] += 1
            agg[key]["total_amount"] += float(d.get("amount", 0.0))
            agg[key]["last_ts"] = max(agg[key]["last_ts"], float(d.get("event_ts", 0.0)))

        links = sorted(agg.values(), key=lambda x: (-x["total_amount"], -x["count"]))[:max_edges]
        active_nodes = {l["source"] for l in links} | {l["target"] for l in links} | hl
        nodes = [
            {
                "id": n,
                "node_type": snap.nodes[n].get("node_type", "unknown"),
                "highlighted": n in hl,
            }
            for n in sorted(active_nodes)
            if snap.has_node(n)
        ]
        return {"as_of": as_of.isoformat(), "nodes": nodes, "links": links}
