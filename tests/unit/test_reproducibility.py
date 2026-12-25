"""Unit tests for Phase 0 reproducibility, config hashing, hypotheses, and dataset catalog."""

from __future__ import annotations

import random

import numpy as np
import pytest

from astraea.reproducibility import (
    canonical_config_hash,
    capture_reproducibility_manifest,
    seed_everything,
)
from research.datasets.catalog import get_dataset_spec, list_datasets
from research.hypotheses.registry import list_experiment_arms, list_hypotheses


@pytest.mark.unit
def test_seed_everything_is_deterministic() -> None:
    seed_everything(12345)
    seq_py_1 = [random.random() for _ in range(5)]
    seq_np_1 = np.random.rand(5).tolist()

    seed_everything(12345)
    seq_py_2 = [random.random() for _ in range(5)]
    seq_np_2 = np.random.rand(5).tolist()

    assert seq_py_1 == seq_py_2
    assert seq_np_1 == seq_np_2


@pytest.mark.unit
def test_canonical_config_hash_is_order_invariant() -> None:
    cfg_a = {"lr": 0.001, "layers": [64, 32], "nested": {"b": 2, "a": 1}}
    cfg_b = {"nested": {"a": 1, "b": 2}, "layers": [64, 32], "lr": 0.001}
    cfg_c = {"nested": {"a": 1, "b": 3}, "layers": [64, 32], "lr": 0.001}

    assert canonical_config_hash(cfg_a) == canonical_config_hash(cfg_b)
    assert canonical_config_hash(cfg_a) != canonical_config_hash(cfg_c)


@pytest.mark.unit
def test_manifest_captures_python_and_hash() -> None:
    manifest = capture_reproducibility_manifest(seed=42, config={"engine": "fraud", "seed": 42})
    assert manifest.seed == 42
    assert len(manifest.config_hash) == 64
    assert manifest.python_version


@pytest.mark.unit
def test_research_registries_populated() -> None:
    hypotheses = list_hypotheses()
    arms = list_experiment_arms()
    datasets = list_datasets()

    assert len(hypotheses) == 5
    assert [a.arm_id for a in arms] == ["MODEL_A", "MODEL_B", "MODEL_C", "MODEL_D"]
    assert len(datasets) >= 12
    assert get_dataset_spec("paysim").is_synthetic is True
    assert get_dataset_spec("dgraph_fin").is_synthetic is False

    with pytest.raises(KeyError):
        get_dataset_spec("unreviewed_random_csv")
