"""Probabilistic Entity Resolution (P2 Knowledge Plane / Phase 1)."""

from __future__ import annotations

from collections import defaultdict
from difflib import SequenceMatcher
from typing import Sequence

from pydantic import BaseModel, Field

from data.contracts.entities import Customer


class EntityMatchEdge(BaseModel):
    left_customer_id: str
    right_customer_id: str
    match_probability: float = Field(..., ge=0.0, le=1.0)
    matched_signals: list[str] = Field(default_factory=list)


class ResolvedEntityCluster(BaseModel):
    resolved_entity_id: str
    member_customer_ids: list[str]
    member_entity_ids: list[str]
    confidence: float = Field(..., ge=0.0, le=1.0)
    match_edges: list[EntityMatchEdge] = Field(default_factory=list)


def _normalize_name(name: str) -> str:
    return " ".join(name.lower().strip().split())


def _name_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, _normalize_name(a), _normalize_name(b)).ratio()


class ProbabilisticEntityResolver:
    """Fellegi-Sunter inspired probabilistic matcher linking duplicate or linked customer records.

    Uses blocking keys (email_hash, phone_hash, address_hash, device_id, name_prefix) to avoid
    quadratic O(N^2) comparisons, then computes log-odds weighted match probability and groups
    matched records into connected entity clusters.
    """

    def __init__(self, match_threshold: float = 0.65) -> None:
        self.match_threshold = match_threshold

    def score_pair(self, a: Customer, b: Customer) -> EntityMatchEdge:
        score = 0.0
        signals: list[str] = []

        if a.email_hash and b.email_hash and a.email_hash == b.email_hash:
            score += 0.55
            signals.append("exact_email_hash")
        if a.phone_hash and b.phone_hash and a.phone_hash == b.phone_hash:
            score += 0.50
            signals.append("exact_phone_hash")
        if a.address_hash and b.address_hash and a.address_hash == b.address_hash:
            score += 0.30
            signals.append("exact_address_hash")

        shared_devices = set(a.device_ids) & set(b.device_ids)
        if shared_devices:
            score += min(0.45, 0.30 + 0.15 * (len(shared_devices) - 1))
            signals.append(f"shared_devices:{len(shared_devices)}")

        name_sim = _name_similarity(a.full_name, b.full_name)
        if name_sim >= 0.85:
            score += 0.35 * name_sim
            signals.append(f"name_similarity:{name_sim:.2f}")
        elif name_sim >= 0.70:
            score += 0.15 * name_sim
            signals.append(f"partial_name_similarity:{name_sim:.2f}")

        prob = min(1.0, max(0.0, score))
        return EntityMatchEdge(
            left_customer_id=a.customer_id,
            right_customer_id=b.customer_id,
            match_probability=prob,
            matched_signals=signals,
        )

    def resolve(self, customers: Sequence[Customer]) -> list[ResolvedEntityCluster]:
        by_id = {c.customer_id: c for c in customers}
        blocks: dict[str, set[str]] = defaultdict(set)

        for c in customers:
            if c.email_hash:
                blocks[f"email:{c.email_hash}"].add(c.customer_id)
            if c.phone_hash:
                blocks[f"phone:{c.phone_hash}"].add(c.customer_id)
            if c.address_hash:
                blocks[f"addr:{c.address_hash}"].add(c.customer_id)
            for d in c.device_ids:
                blocks[f"dev:{d}"].add(c.customer_id)
            norm = _normalize_name(c.full_name)
            if len(norm) >= 4:
                blocks[f"name:{norm[:4]}"].add(c.customer_id)

        candidate_pairs: set[tuple[str, str]] = set()
        for members in blocks.values():
            sorted_m = sorted(members)
            for i in range(len(sorted_m)):
                for j in range(i + 1, len(sorted_m)):
                    candidate_pairs.add((sorted_m[i], sorted_m[j]))

        adj: dict[str, list[EntityMatchEdge]] = defaultdict(list)
        for left_id, right_id in sorted(candidate_pairs):
            edge = self.score_pair(by_id[left_id], by_id[right_id])
            if edge.match_probability >= self.match_threshold:
                adj[left_id].append(edge)
                adj[right_id].append(edge)

        visited: set[str] = set()
        clusters: list[ResolvedEntityCluster] = []
        cluster_idx = 0

        for cid in sorted(by_id.keys()):
            if cid in visited:
                continue
            comp_ids: list[str] = []
            comp_edges: dict[tuple[str, str], EntityMatchEdge] = {}
            stack = [cid]
            while stack:
                cur = stack.pop()
                if cur in visited:
                    continue
                visited.add(cur)
                comp_ids.append(cur)
                for e in adj.get(cur, []):
                    key = (e.left_customer_id, e.right_customer_id)
                    comp_edges[key] = e
                    nxt = e.right_customer_id if e.left_customer_id == cur else e.left_customer_id
                    if nxt not in visited:
                        stack.append(nxt)

            comp_ids.sort()
            edges_list = list(comp_edges.values())
            conf = (
                float(sum(e.match_probability for e in edges_list) / len(edges_list))
                if edges_list
                else 1.0
            )
            cluster_idx += 1
            clusters.append(
                ResolvedEntityCluster(
                    resolved_entity_id=f"res_ent_{cluster_idx:05d}",
                    member_customer_ids=comp_ids,
                    member_entity_ids=sorted({by_id[m].entity_id for m in comp_ids}),
                    confidence=conf,
                    match_edges=edges_list,
                )
            )

        return clusters
