"""Unit tests for real-world dataset adapters (generic CSV/Parquet & Elliptic snapshot causality)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data.ingestion.real_datasets import RealEllipticDataset, load_custom_tabular_fraud_csv


@pytest.mark.unit
def test_custom_tabular_fraud_csv_loader_chronological(tmp_path: Path) -> None:
    csv_path = tmp_path / "sample_real.csv"
    df = pd.DataFrame(
        {
            "event_ts": [300.0, 100.0, 200.0, 400.0],
            "amt": [50.0, 10.0, 900.0, 25.0],
            "f1": [1.0, 2.0, 3.0, 4.0],
            "f2": [0.1, 0.2, 0.3, 0.4],
            "acct": ["a1", "a2", "a1", "a3"],
            "is_fraud": [0, 0, 1, 0],
        }
    )
    df.to_csv(csv_path, index=False)

    fm = load_custom_tabular_fraud_csv(
        file_path=csv_path,
        timestamp_col="event_ts",
        amount_col="amt",
        label_col="is_fraud",
        feature_cols=["f1", "f2"],
        entity_col="acct",
    )
    assert list(fm.timestamps) == [100.0, 200.0, 300.0, 400.0]
    assert list(fm.y) == [0, 1, 0, 0]
    assert fm.X.shape == (4, 2)


@pytest.mark.unit
def test_elliptic_temporal_snapshot_blocks_future_nodes_and_edges() -> None:
    ds = RealEllipticDataset(
        dataset_id="elliptic_bitcoin",
        node_ids=np.array([10, 20, 30, 40]),
        node_features=np.ones((4, 5), dtype=np.float32),
        time_steps=np.array([1, 2, 10, 12]),
        labels=np.array([0, 1, 0, 1]),
        edge_index=np.array([[0, 1, 2], [1, 2, 3]]),
        edge_time_steps=np.array([2, 10, 12]),
    )
    snap = ds.build_temporal_snapshot(max_time_step=5)
    # Only edge (0 -> 1) at timestep 2 should remain
    assert snap.edge_index.shape == (2, 1)
    # Future nodes (indices 2 and 3) MUST have zeroed features
    assert np.all(snap.node_features[:2] == 1.0)
    assert np.all(snap.node_features[2:] == 0.0)
