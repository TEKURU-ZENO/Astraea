"""Temporal Money Flow Intelligence (Engine 02 — investigative flow indicators)."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Sequence

from pydantic import BaseModel, Field

from data.contracts.entities import Transaction

INVESTIGATIVE_DISCLAIMER = (
    "Investigative money-flow indicator only; does not establish criminal activity."
)


class CircularFlowIndicator(BaseModel):
    cycle_accounts: list[str]
    transaction_ids: list[str]
    start_timestamp: datetime
    end_timestamp: datetime
    duration_minutes: float
    initial_amount: float
    retained_value_ratio: float
    disclaimer: str = INVESTIGATIVE_DISCLAIMER


class LayeringIndicator(BaseModel):
    account_id: str
    inflow_amount: float
    outflow_amount: float
    pass_through_ratio: float
    holding_minutes: float
    window_start: datetime
    disclaimer: str = INVESTIGATIVE_DISCLAIMER


class StructuringIndicator(BaseModel):
    source_account_id: str
    target_account_id: str
    split_count: int
    total_amount: float
    transaction_ids: list[str]
    window_hours: float
    disclaimer: str = INVESTIGATIVE_DISCLAIMER


class DormantSpikeIndicator(BaseModel):
    account_id: str
    dormant_days: float
    spike_amount: float
    transaction_id: str
    event_timestamp: datetime
    disclaimer: str = INVESTIGATIVE_DISCLAIMER


class MoneyFlowReport(BaseModel):
    as_of: datetime
    circular_flows: list[CircularFlowIndicator] = Field(default_factory=list)
    layering_accounts: list[LayeringIndicator] = Field(default_factory=list)
    structuring_bursts: list[StructuringIndicator] = Field(default_factory=list)
    dormant_spikes: list[DormantSpikeIndicator] = Field(default_factory=list)
    flagged_accounts: list[str] = Field(default_factory=list)


class TemporalMoneyFlowAnalyzer:
    """Reconstructs temporal money flows strictly <= as_of to surface investigative indicators."""

    def analyze(
        self,
        transactions: Sequence[Transaction],
        as_of: datetime,
        max_cycle_len: int = 5,
        max_cycle_minutes: float = 240.0,
        min_retained_ratio: float = 0.80,
        min_cycle_amount: float = 1_000.0,
        structuring_low: float = 9_000.0,
        structuring_high: float = 10_000.0,
        dormant_days_threshold: float = 10.0,
    ) -> MoneyFlowReport:
        # Strict point-in-time filter
        txs = sorted(
            [t for t in transactions if t.provenance.event_timestamp <= as_of],
            key=lambda t: t.provenance.event_timestamp,
        )

        # Build outgoing adjacency list sorted by timestamp for high-value transfers
        out_edges: dict[str, list[Transaction]] = defaultdict(list)
        in_edges: dict[str, list[Transaction]] = defaultdict(list)
        for tx in txs:
            out_edges[tx.source_account_id].append(tx)
            in_edges[tx.target_account_id].append(tx)

        # 1. Time-respecting circular money flows (bounded DFS on high-value transfers)
        circular_flows: list[CircularFlowIndicator] = []
        seen_cycle_keys: set[tuple[str, ...]] = set()
        high_val_txs = [t for t in txs if t.amount >= min_cycle_amount]
        hv_out: dict[str, list[Transaction]] = defaultdict(list)
        for t in high_val_txs:
            hv_out[t.source_account_id].append(t)

        for start_tx in high_val_txs:
            origin = start_tx.source_account_id
            start_ts = start_tx.provenance.event_timestamp
            # Stack entries: (current_node, path_nodes, path_txs, last_ts, min_amt)
            stack: list[tuple[str, list[str], list[Transaction], datetime, float]] = [
                (
                    start_tx.target_account_id,
                    [origin, start_tx.target_account_id],
                    [start_tx],
                    start_ts,
                    start_tx.amount,
                )
            ]
            while stack:
                cur, path_nodes, path_txs, last_ts, min_amt = stack.pop()
                if len(path_txs) >= max_cycle_len:
                    continue
                for nxt_tx in hv_out.get(cur, []):
                    nxt_ts = nxt_tx.provenance.event_timestamp
                    if nxt_ts < last_ts:
                        continue
                    span_min = (nxt_ts - start_ts).total_seconds() / 60.0
                    if span_min > max_cycle_minutes:
                        break  # sorted chronologically
                    if nxt_tx.amount > start_tx.amount * 1.15:
                        continue
                    new_min = min(min_amt, nxt_tx.amount)
                    retained = new_min / start_tx.amount
                    if retained < min_retained_ratio:
                        continue
                    nxt_node = nxt_tx.target_account_id
                    if nxt_node == origin and len(path_txs) >= 2:
                        cycle_tx_ids = tuple(t.transaction_id for t in path_txs) + (nxt_tx.transaction_id,)
                        sig = tuple(sorted(cycle_tx_ids))
                        if sig not in seen_cycle_keys:
                            seen_cycle_keys.add(sig)
                            circular_flows.append(
                                CircularFlowIndicator(
                                    cycle_accounts=path_nodes + [origin],
                                    transaction_ids=list(cycle_tx_ids),
                                    start_timestamp=start_ts,
                                    end_timestamp=nxt_ts,
                                    duration_minutes=round(span_min, 2),
                                    initial_amount=round(start_tx.amount, 2),
                                    retained_value_ratio=round(retained, 4),
                                )
                            )
                    elif nxt_node not in path_nodes:
                        stack.append(
                            (
                                nxt_node,
                                path_nodes + [nxt_node],
                                path_txs + [nxt_tx],
                                nxt_ts,
                                new_min,
                            )
                        )

        # 2. Rapid pass-through / layering accounts
        layering: list[LayeringIndicator] = []
        seen_layer_accts: set[str] = set()
        for acct, ins in in_edges.items():
            outs = out_edges.get(acct, [])
            if not outs:
                continue
            for in_tx in ins:
                if in_tx.amount < min_cycle_amount:
                    continue
                t_in = in_tx.provenance.event_timestamp
                matched_out = 0.0
                min_hold = float("inf")
                for out_tx in outs:
                    dt_min = (out_tx.provenance.event_timestamp - t_in).total_seconds() / 60.0
                    if 0.0 <= dt_min <= 90.0:
                        matched_out += out_tx.amount
                        min_hold = min(min_hold, dt_min)
                ratio = matched_out / in_tx.amount
                if 0.85 <= ratio <= 1.15 and acct not in seen_layer_accts:
                    seen_layer_accts.add(acct)
                    layering.append(
                        LayeringIndicator(
                            account_id=acct,
                            inflow_amount=round(in_tx.amount, 2),
                            outflow_amount=round(matched_out, 2),
                            pass_through_ratio=round(ratio, 4),
                            holding_minutes=round(min_hold, 2),
                            window_start=t_in,
                        )
                    )

        # 3. Structuring / smurfing (multiple near-threshold splits within 24h)
        structuring: list[StructuringIndicator] = []
        near_by_pair: dict[tuple[str, str], list[Transaction]] = defaultdict(list)
        for tx in txs:
            if structuring_low <= tx.amount < structuring_high:
                near_by_pair[(tx.source_account_id, tx.target_account_id)].append(tx)
        for (src, dst), group in near_by_pair.items():
            if len(group) >= 3:
                # Check if any 3 consecutive transfers occur within 24 hours
                for i in range(len(group) - 2):
                    window = group[i : i + 3]
                    hrs = (
                        window[-1].provenance.event_timestamp - window[0].provenance.event_timestamp
                    ).total_seconds() / 3600.0
                    if hrs <= 24.0:
                        structuring.append(
                            StructuringIndicator(
                                source_account_id=src,
                                target_account_id=dst,
                                split_count=len(window),
                                total_amount=round(sum(t.amount for t in window), 2),
                                transaction_ids=[t.transaction_id for t in window],
                                window_hours=round(hrs, 2),
                            )
                        )
                        break

        # 4. Dormant-to-active sudden volume spikes
        dormant_spikes: list[DormantSpikeIndicator] = []
        for acct, outs in out_edges.items():
            if len(outs) < 2:
                continue
            running_mean = outs[0].amount
            for idx in range(1, len(outs)):
                prev_t = outs[idx - 1].provenance.event_timestamp
                cur_t = outs[idx].provenance.event_timestamp
                gap_days = (cur_t - prev_t).total_seconds() / 86_400.0
                if gap_days >= dormant_days_threshold and outs[idx].amount >= max(2_000.0, 4.0 * running_mean):
                    dormant_spikes.append(
                        DormantSpikeIndicator(
                            account_id=acct,
                            dormant_days=round(gap_days, 2),
                            spike_amount=round(outs[idx].amount, 2),
                            transaction_id=outs[idx].transaction_id,
                            event_timestamp=cur_t,
                        )
                    )
                running_mean = 0.8 * running_mean + 0.2 * outs[idx].amount

        flagged: set[str] = set()
        for cf in circular_flows:
            flagged.update(cf.cycle_accounts)
        for la in layering:
            flagged.add(la.account_id)
        for sb in structuring:
            flagged.add(sb.source_account_id)
            flagged.add(sb.target_account_id)
        for ds in dormant_spikes:
            flagged.add(ds.account_id)

        return MoneyFlowReport(
            as_of=as_of,
            circular_flows=circular_flows,
            layering_accounts=layering,
            structuring_bursts=structuring,
            dormant_spikes=dormant_spikes,
            flagged_accounts=sorted(flagged),
        )
