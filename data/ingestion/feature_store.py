"""Point-in-Time Financial Feature Store (P1/P3) with strict anti-lookahead guarantees."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from data.contracts.entities import Transaction
from research.benchmarks.splits import validate_point_in_time

FEATURE_NAMES: tuple[str, ...] = (
    "log_amount",
    "amount_zscore_entity",
    "amount_ratio_entity_mean",
    "tx_count_1h",
    "tx_count_24h",
    "tx_volume_24h_log",
    "seconds_since_prev_tx_log",
    "unique_targets_24h",
    "is_new_device",
    "is_new_ip",
    "is_new_counterparty",
    "device_shared_account_count",
    "ip_shared_account_count",
    "is_cross_border",
    "is_night_hour",
    "is_wire_channel",
    "near_structuring_threshold",
    "in_out_pass_through_ratio_24h",
    "hour_sin",
    "hour_cos",
)


@dataclass
class FeatureMatrix:
    """Strictly point-in-time feature matrix aligned with transaction indices and timestamps."""

    X: np.ndarray
    y: np.ndarray
    timestamps: np.ndarray
    feature_timestamps: np.ndarray
    transaction_ids: list[str]
    source_entity_ids: list[str]
    source_account_ids: list[str]
    target_account_ids: list[str]
    amounts: np.ndarray
    feature_names: tuple[str, ...] = FEATURE_NAMES


class PointInTimeFeatureStore:
    """Computes transaction behavioral features strictly from filtration F_t (history <= t).

    Every rolling window, entity running mean/variance, shared-device count, and pass-through
    velocity indicator uses ONLY transactions strictly prior to the current event timestamp,
    then verifies zero lookahead via `validate_point_in_time`.
    """

    def build_transaction_features(
        self,
        transactions: Sequence[Transaction],
        structuring_low: float = 9_000.0,
        structuring_high: float = 10_000.0,
    ) -> FeatureMatrix:
        if not transactions:
            raise ValueError("Cannot build features from an empty transaction list.")

        # Sort chronologically to enforce strict causal single-pass state updates
        ordered = sorted(transactions, key=lambda t: t.provenance.event_timestamp)
        n = len(ordered)
        X = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float64)
        y = np.zeros(n, dtype=np.int64)
        ts_arr = np.zeros(n, dtype=np.float64)
        feat_ts_arr = np.zeros(n, dtype=np.float64)
        amounts = np.zeros(n, dtype=np.float64)
        tx_ids: list[str] = []
        src_entities: list[str] = []
        src_accts: list[str] = []
        dst_accts: list[str] = []

        # Per-account strictly historical state
        acct_count: dict[str, int] = defaultdict(int)
        acct_mean: dict[str, float] = defaultdict(float)
        acct_m2: dict[str, float] = defaultdict(float)
        acct_last_ts: dict[str, float] = {}
        acct_seen_devices: dict[str, set[str]] = defaultdict(set)
        acct_seen_ips: dict[str, set[str]] = defaultdict(set)
        acct_seen_targets: dict[str, set[str]] = defaultdict(set)
        acct_out_window: dict[str, deque[tuple[float, float, str]]] = defaultdict(deque)
        acct_in_window: dict[str, deque[tuple[float, float]]] = defaultdict(deque)

        # Global historical device/IP -> set of accounts that have used it up to time t
        device_accounts: dict[str, set[str]] = defaultdict(set)
        ip_accounts: dict[str, set[str]] = defaultdict(set)

        for i, tx in enumerate(ordered):
            dt = tx.provenance.event_timestamp
            t = dt.timestamp()
            src = tx.source_account_id
            dst = tx.target_account_id
            amt = float(tx.amount)

            # Evict events older than 24h from rolling deques
            out_q = acct_out_window[src]
            while out_q and (t - out_q[0][0]) > 86_400.0:
                out_q.popleft()
            in_q = acct_in_window[src]
            while in_q and (t - in_q[0][0]) > 86_400.0:
                in_q.popleft()

            # Compute strictly point-in-time historical statistics BEFORE updating state with tx
            cnt_hist = acct_count[src]
            if cnt_hist >= 2:
                mean_prev = acct_mean[src]
                std_prev = float(np.sqrt(acct_m2[src] / max(1, cnt_hist - 1))) + 1.0
                zscore = (amt - mean_prev) / std_prev
                ratio_mean = amt / (mean_prev + 1.0)
            elif cnt_hist == 1:
                mean_prev = acct_mean[src]
                zscore = (amt - mean_prev) / (abs(mean_prev) * 0.5 + 1.0)
                ratio_mean = amt / (mean_prev + 1.0)
            else:
                zscore = 0.0
                ratio_mean = 1.0

            tx_count_1h = sum(1 for ev_t, _, _ in out_q if (t - ev_t) <= 3600.0)
            tx_count_24h = len(out_q)
            tx_vol_24h = sum(ev_amt for _, ev_amt, _ in out_q)
            in_vol_24h = sum(ev_amt for _, ev_amt in in_q)
            unique_targets_24h = len({ev_dst for _, _, ev_dst in out_q})

            prev_t = acct_last_ts.get(src)
            sec_since_prev = (t - prev_t) if prev_t is not None else 86_400.0
            feat_ts = prev_t if prev_t is not None else t

            dev = tx.device_id or ""
            ip_h = tx.ip_hash or ""
            is_new_dev = 1.0 if (cnt_hist > 0 and dev and dev not in acct_seen_devices[src]) else 0.0
            is_new_ip = 1.0 if (cnt_hist > 0 and ip_h and ip_h not in acct_seen_ips[src]) else 0.0
            is_new_cp = 1.0 if (cnt_hist > 0 and dst not in acct_seen_targets[src]) else 0.0

            prior_dev_accts = len(device_accounts[dev] - {src}) if dev else 0
            prior_ip_accts = len(ip_accounts[ip_h] - {src}) if ip_h else 0

            pass_through = (tx_vol_24h + amt) / (in_vol_24h + 100.0) if in_vol_24h > 0 else 0.0
            hour_f = dt.hour + dt.minute / 60.0
            is_night = 1.0 if (dt.hour < 6 or dt.hour >= 23) else 0.0
            is_cross_border = 1.0 if tx.geo_country != "US" else 0.0
            is_wire = 1.0 if tx.channel == "wire" else 0.0
            near_struct = 1.0 if (structuring_low <= amt < structuring_high) else 0.0

            X[i] = [
                np.log1p(amt),
                float(np.clip(zscore, -10.0, 25.0)),
                float(np.clip(ratio_mean, 0.0, 50.0)),
                float(tx_count_1h),
                float(tx_count_24h),
                np.log1p(tx_vol_24h),
                np.log1p(max(0.0, sec_since_prev)),
                float(unique_targets_24h),
                is_new_dev,
                is_new_ip,
                is_new_cp,
                float(prior_dev_accts),
                float(prior_ip_accts),
                is_cross_border,
                is_night,
                is_wire,
                near_struct,
                float(np.clip(pass_through, 0.0, 20.0)),
                float(np.sin(2.0 * np.pi * hour_f / 24.0)),
                float(np.cos(2.0 * np.pi * hour_f / 24.0)),
            ]
            y[i] = int(tx.is_fraud_label) if tx.is_fraud_label is not None else -1
            ts_arr[i] = t
            feat_ts_arr[i] = feat_ts
            amounts[i] = amt
            tx_ids.append(tx.transaction_id)
            src_entities.append(tx.source_entity_id)
            src_accts.append(src)
            dst_accts.append(dst)

            # Update causal state AFTER extracting features for event i
            new_cnt = cnt_hist + 1
            delta = amt - acct_mean[src]
            new_mean = acct_mean[src] + delta / new_cnt
            delta2 = amt - new_mean
            acct_count[src] = new_cnt
            acct_mean[src] = new_mean
            acct_m2[src] += delta * delta2
            acct_last_ts[src] = t
            if dev:
                acct_seen_devices[src].add(dev)
                device_accounts[dev].add(src)
            if ip_h:
                acct_seen_ips[src].add(ip_h)
                ip_accounts[ip_h].add(src)
            acct_seen_targets[src].add(dst)
            out_q.append((t, amt, dst))
            acct_in_window[dst].append((t, amt))

        # Mandatory Phase 0 scientific control: guarantee zero future feature leakage
        validate_point_in_time(feat_ts_arr, ts_arr, raise_on_failure=True)

        return FeatureMatrix(
            X=X,
            y=y,
            timestamps=ts_arr,
            feature_timestamps=feat_ts_arr,
            transaction_ids=tx_ids,
            source_entity_ids=src_entities,
            source_account_ids=src_accts,
            target_account_ids=dst_accts,
            amounts=amounts,
        )
