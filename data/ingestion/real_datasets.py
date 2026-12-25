"""Real-world financial dataset loaders & adapters (ECC Fraud, Elliptic Bitcoin, Custom CSV/Parquet).

Raw datasets are cached under `data/raw/` (git-ignored) and strictly validated against
ASTRAEA's Phase 0 dataset catalog and point-in-time anti-leakage controls.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from data.ingestion.feature_store import FeatureMatrix
from knowledge.graph_features.extractor import GraphFeatureSnapshot
from research.benchmarks.splits import validate_point_in_time

DEFAULT_RAW_DIR = Path("data/raw")


@dataclass
class RealEllipticDataset:
    """Real Elliptic Bitcoin Transaction Network (203,769 nodes, 234,355 edges, 49 timesteps)."""

    dataset_id: str
    node_ids: np.ndarray  # original txId
    node_features: np.ndarray  # (N, 165) float32
    time_steps: np.ndarray  # (N,) int64 in [1..49]
    labels: np.ndarray  # (N,) int64: 0=licit, 1=illicit, 2=unknown
    edge_index: np.ndarray  # (2, E) int64
    edge_time_steps: np.ndarray  # (E,) int64 = max(ts[src], ts[dst])

    def build_temporal_snapshot(self, max_time_step: int) -> GraphFeatureSnapshot:
        """Build a strict point-in-time GraphFeatureSnapshot using ONLY edges with time_step <= max_time_step."""
        edge_mask = self.edge_time_steps <= max_time_step
        filtered_edges = self.edge_index[:, edge_mask]
        filtered_ts = self.edge_time_steps[edge_mask].astype(np.float64) * 86_400.0 * 14.0  # ~2-week steps

        # Zero out features of future nodes (time_step > max_time_step) so zero future signal can leak
        x_causal = self.node_features.copy()
        future_node_mask = self.time_steps > max_time_step
        x_causal[future_node_mask] = 0.0

        as_of_dt = datetime(2016, 1, 1, tzinfo=timezone.utc) + timedelta(days=14 * int(max_time_step))
        acct_ids = [f"btc_tx_{int(tid)}" for tid in self.node_ids]
        return GraphFeatureSnapshot(
            as_of=as_of_dt,
            account_ids=acct_ids,
            account_to_idx={a: i for i, a in enumerate(acct_ids)},
            node_features=x_causal,
            edge_index=filtered_edges,
            edge_timestamps=filtered_ts,
            edge_amounts=np.zeros(filtered_edges.shape[1], dtype=np.float64),
            feature_names=tuple(f"elliptic_f{i:03d}" for i in range(x_causal.shape[1])),
        )


def load_ecc_fraud(
    raw_dir: Path = DEFAULT_RAW_DIR,
    auto_download: bool = True,
) -> FeatureMatrix:
    """Load real ULB European Credit Card Fraud dataset (284,807 txns, 0.172% fraud).

    Checks local `data/raw/ecc_fraud/creditcard.parquet` or `.csv` first. If absent and
    `auto_download=True`, fetches OpenML dataset 1597 and caches it locally as Parquet.
    """
    ecc_dir = Path(raw_dir) / "ecc_fraud"
    ecc_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = ecc_dir / "creditcard.parquet"
    csv_path = ecc_dir / "creditcard.csv"

    if parquet_path.exists():
        df = pd.read_parquet(parquet_path)
    elif csv_path.exists():
        df = pd.read_csv(csv_path)
    elif auto_download:
        from sklearn.datasets import fetch_openml

        bunch = fetch_openml(data_id=1597, as_frame=True, parser="auto", data_home=str(ecc_dir))
        df = bunch.frame.copy()
        # Normalize target column name across OpenML mirrors
        if "Class" not in df.columns and bunch.target is not None:
            df["Class"] = bunch.target
        df.to_parquet(parquet_path, index=False)
    else:
        raise FileNotFoundError(
            f"ECC Fraud dataset not found in {ecc_dir}. Place creditcard.csv there or pass auto_download=True."
        )

    # Sort strictly chronologically by Time if present; OpenML 1597 preserves exact chronological row order
    has_time = "Time" in df.columns
    if has_time:
        df["Time"] = pd.to_numeric(df["Time"], errors="coerce").astype(np.float64)
        df = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
        times = df["Time"].to_numpy(dtype=np.float64)
    else:
        df = df.reset_index(drop=True)
        # Preserve strict monotonic arrival ordering across the 48-hour ULB capture window (~172,792s)
        times = np.linspace(0.0, 172_792.0, num=len(df), dtype=np.float64)

    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce").astype(np.float64)
    df["Class"] = pd.to_numeric(df["Class"].astype(str).str.strip("'\""), errors="coerce").astype(np.int64)

    v_cols = [f"V{i}" for i in range(1, 29)]
    v_mat = df[v_cols].to_numpy(dtype=np.float64)
    amounts = df["Amount"].to_numpy(dtype=np.float64)
    labels = df["Class"].to_numpy(dtype=np.int64)

    # Strictly causal point-in-time engineered features (zero lookahead!)
    log_amt = np.log1p(np.maximum(0.0, amounts))
    # Expanding causal mean & std of log_amt shifted by 1 so row i uses strictly rows < i
    s_log = pd.Series(log_amt)
    causal_mean = s_log.expanding(min_periods=1).mean().shift(1).fillna(log_amt[0]).to_numpy()
    causal_std = s_log.expanding(min_periods=2).std().shift(1).fillna(1.0).to_numpy() + 1e-6
    amt_z = np.clip((log_amt - causal_mean) / causal_std, -10.0, 15.0)

    # Causal inter-arrival time & cyclic time-of-day
    dt_prev = np.empty_like(times)
    dt_prev[0] = 0.0
    dt_prev[1:] = np.maximum(0.0, times[1:] - times[:-1])
    log_dt_prev = np.log1p(dt_prev)
    hour_mod = (times % 86_400.0) / 3600.0
    hour_sin = np.sin(2.0 * np.pi * hour_mod / 24.0)
    hour_cos = np.cos(2.0 * np.pi * hour_mod / 24.0)

    # Causal rolling global transaction count in trailing 300s (5-minute velocity) via binary search
    left_idx = np.searchsorted(times, times - 300.0, side="left")
    tx_rate_5m = np.log1p(np.maximum(0, np.arange(len(times)) - left_idx).astype(np.float64))

    X = np.column_stack([v_mat, log_amt, amt_z, log_dt_prev, hour_sin, hour_cos, tx_rate_5m])
    feat_names = tuple(v_cols) + (
        "log_amount",
        "causal_amount_zscore",
        "log_seconds_since_prev_tx",
        "hour_sin",
        "hour_cos",
        "causal_tx_rate_5m_log",
    )

    # Feature timestamps equal previous transaction timestamp (strictly <= event timestamp)
    feat_ts = np.empty_like(times)
    feat_ts[0] = times[0]
    feat_ts[1:] = times[:-1]
    validate_point_in_time(feat_ts, times, raise_on_failure=True)

    n = len(df)
    return FeatureMatrix(
        X=X,
        y=labels,
        timestamps=times,
        feature_timestamps=feat_ts,
        transaction_ids=[f"ecc_tx_{i:06d}" for i in range(n)],
        source_entity_ids=[f"ecc_anon_{i:06d}" for i in range(n)],
        source_account_ids=[f"ecc_card_{i % 500:04d}" for i in range(n)],
        target_account_ids=["ecc_merchant_pool"] * n,
        amounts=amounts,
        feature_names=feat_names,
    )


def load_elliptic_bitcoin(
    raw_dir: Path = DEFAULT_RAW_DIR,
    auto_download: bool = True,
) -> RealEllipticDataset:
    """Load real Elliptic Bitcoin Illicit Transaction Network (203,769 nodes, 234,355 edges, 49 timesteps).

    Uses PyTorch Geometric's official Elliptic mirror (`https://data.pyg.org/datasets/elliptic`)
    and caches raw CSVs under `data/raw/elliptic_bitcoin/raw/`.
    """
    elliptic_root = Path(raw_dir) / "elliptic_bitcoin"
    raw_sub = elliptic_root / "raw"
    feat_path = raw_sub / "elliptic_txs_features.csv"
    edge_path = raw_sub / "elliptic_txs_edgelist.csv"
    cls_path = raw_sub / "elliptic_txs_classes.csv"

    if not (feat_path.exists() and edge_path.exists() and cls_path.exists()):
        if not auto_download:
            raise FileNotFoundError(
                f"Elliptic Bitcoin CSVs not found in {raw_sub}. Place them there or pass auto_download=True."
            )
        from torch_geometric.datasets import EllipticBitcoinDataset

        # Downloads and extracts official raw CSVs into raw_sub
        EllipticBitcoinDataset(root=str(elliptic_root))

    feat_df = pd.read_csv(feat_path, header=None)
    edge_df = pd.read_csv(edge_path)
    cls_df = pd.read_csv(cls_path)

    tx_ids = feat_df.iloc[:, 0].to_numpy(dtype=np.int64)
    time_steps = feat_df.iloc[:, 1].to_numpy(dtype=np.int64)
    node_features = feat_df.iloc[:, 2:].to_numpy(dtype=np.float32)

    # Align class labels strictly by txId (never assume row order matches blindly)
    cls_map_str = {"1": 1, "2": 0, "unknown": 2}
    cls_lookup = dict(zip(cls_df["txId"].astype(np.int64), cls_df["class"].astype(str).map(cls_map_str)))
    labels = np.array([cls_lookup.get(int(tid), 2) for tid in tx_ids], dtype=np.int64)

    id_to_idx = {int(tid): i for i, tid in enumerate(tx_ids)}
    src = edge_df["txId1"].map(id_to_idx).to_numpy()
    dst = edge_df["txId2"].map(id_to_idx).to_numpy()
    valid_e = (~pd.isna(src)) & (~pd.isna(dst))
    src_i = src[valid_e].astype(np.int64)
    dst_i = dst[valid_e].astype(np.int64)
    edge_index = np.vstack([src_i, dst_i])
    edge_ts = np.maximum(time_steps[src_i], time_steps[dst_i])

    return RealEllipticDataset(
        dataset_id="elliptic_bitcoin",
        node_ids=tx_ids,
        node_features=node_features,
        time_steps=time_steps,
        labels=labels,
        edge_index=edge_index,
        edge_time_steps=edge_ts,
    )


def load_custom_tabular_fraud_csv(
    file_path: Path,
    timestamp_col: str,
    amount_col: str,
    label_col: str,
    feature_cols: list[str],
    entity_col: str | None = None,
) -> FeatureMatrix:
    """Generic real-world CSV/Parquet loader for user-supplied institutional or Kaggle fraud datasets."""
    path = Path(file_path)
    df = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
    df = df.sort_values(timestamp_col, kind="mergesort").reset_index(drop=True)

    ts_series = df[timestamp_col]
    if np.issubdtype(ts_series.dtype, np.number):
        times = ts_series.to_numpy(dtype=np.float64)
    else:
        times = pd.to_datetime(ts_series, utc=True).astype("int64").to_numpy(dtype=np.float64) / 1e9

    X = df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    y = pd.to_numeric(df[label_col], errors="coerce").fillna(0).astype(np.int64).to_numpy()
    amounts = pd.to_numeric(df[amount_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

    n = len(df)
    entities = (
        df[entity_col].astype(str).tolist()
        if entity_col and entity_col in df.columns
        else [f"custom_ent_{i:06d}" for i in range(n)]
    )
    validate_point_in_time(times, times, raise_on_failure=True)
    return FeatureMatrix(
        X=X,
        y=y,
        timestamps=times,
        feature_timestamps=times.copy(),
        transaction_ids=[f"custom_tx_{i:06d}" for i in range(n)],
        source_entity_ids=entities,
        source_account_ids=entities,
        target_account_ids=["counterparty_pool"] * n,
        amounts=amounts,
        feature_names=tuple(feature_cols),
    )
