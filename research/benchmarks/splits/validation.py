"""Anti-leakage validation and immutable SHA-256 hashed split artifacts for ASBP-2."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from pydantic import BaseModel, Field


class LeakageError(ValueError):
    """Raised when a split or feature pipeline violates temporal or entity anti-leakage rules."""


@dataclass(frozen=True)
class LeakageReport:
    """Structured attestation of temporal and entity-level anti-leakage checks."""

    passed: bool
    chronological_ok: bool
    embargo_ok: bool
    index_disjoint_ok: bool
    entity_disjoint_ok: bool
    embargo_delta: float
    train_max_ts: float
    val_min_ts: float
    val_max_ts: float
    test_min_ts: float
    violations: tuple[str, ...]


@dataclass(frozen=True)
class SplitResult:
    """Chronological train/validation/test index split paired with its verified LeakageReport."""

    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    dropped_embargo_count: int
    dropped_entity_overlap_count: int
    leakage_report: LeakageReport


class ImmutableSplitArtifact(BaseModel):
    """Persisted, content-addressed split specification guaranteeing identical test indices across models."""

    split_id: str
    dataset_id: str
    protocol_type: str
    description: str
    entity_disjoint_required: bool
    entity_disjoint_rationale: str
    embargo_delta: float = 0.0
    n_train: int
    n_val: int
    n_test: int
    leakage_passed: bool
    split_hash: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_indices(
        cls,
        split_id: str,
        dataset_id: str,
        protocol_type: str,
        description: str,
        train_idx: np.ndarray,
        val_idx: np.ndarray,
        test_idx: np.ndarray,
        entity_disjoint_required: bool,
        entity_disjoint_rationale: str,
        embargo_delta: float = 0.0,
        leakage_passed: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> ImmutableSplitArtifact:
        h = hashlib.sha256()
        for label, arr in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
            h.update(label.encode("utf-8"))
            h.update(np.asarray(arr, dtype=np.int64).tobytes())
        return cls(
            split_id=split_id,
            dataset_id=dataset_id,
            protocol_type=protocol_type,
            description=description,
            entity_disjoint_required=entity_disjoint_required,
            entity_disjoint_rationale=entity_disjoint_rationale,
            embargo_delta=embargo_delta,
            n_train=int(len(train_idx)),
            n_val=int(len(val_idx)),
            n_test=int(len(test_idx)),
            leakage_passed=leakage_passed,
            split_hash=h.hexdigest(),
            metadata=metadata or {},
        )

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.split_id}.json"
        path.write_text(json.dumps(self.model_dump(mode="json"), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path


def to_numeric_timestamps(timestamps: Sequence[Any]) -> np.ndarray:
    arr = np.asarray(timestamps)
    if arr.ndim != 1:
        raise ValueError("timestamps must be a 1D sequence")
    if np.issubdtype(arr.dtype, np.datetime64):
        return arr.astype("datetime64[ns]").astype(np.float64) / 1e9
    if arr.dtype == object and len(arr) > 0 and hasattr(arr[0], "timestamp"):
        return np.array([float(t.timestamp()) for t in arr], dtype=np.float64)
    return arr.astype(np.float64)


def validate_split_integrity(
    timestamps: Sequence[Any],
    train_idx: Sequence[int] | np.ndarray,
    val_idx: Sequence[int] | np.ndarray,
    test_idx: Sequence[int] | np.ndarray,
    embargo_delta: float = 0.0,
    entity_ids: Sequence[Any] | None = None,
    require_entity_disjoint: bool = False,
    raise_on_failure: bool = True,
) -> LeakageReport:
    """Audit a train/val/test split for overlap, temporal ordering, embargo, and entity leakage."""
    ts = to_numeric_timestamps(timestamps)
    tr = np.asarray(train_idx, dtype=np.int64)
    va = np.asarray(val_idx, dtype=np.int64)
    te = np.asarray(test_idx, dtype=np.int64)

    violations: list[str] = []
    if len(tr) == 0 or len(va) == 0 or len(te) == 0:
        violations.append("One or more splits (train, val, test) are empty.")

    tr_set, va_set, te_set = set(tr.tolist()), set(va.tolist()), set(te.tolist())
    index_disjoint_ok = (
        tr_set.isdisjoint(va_set) and tr_set.isdisjoint(te_set) and va_set.isdisjoint(te_set)
    )
    if not index_disjoint_ok:
        violations.append("Index overlap detected between train, val, and/or test splits.")

    train_max = float(np.max(ts[tr])) if len(tr) else float("nan")
    val_min = float(np.min(ts[va])) if len(va) else float("nan")
    val_max = float(np.max(ts[va])) if len(va) else float("nan")
    test_min = float(np.min(ts[te])) if len(te) else float("nan")

    chronological_ok = bool(len(tr) and len(va) and len(te) and train_max <= val_min and val_max <= test_min)
    if not chronological_ok:
        violations.append(
            f"Chronological order violated: train_max={train_max}, val=[{val_min}, {val_max}], test_min={test_min}."
        )

    embargo_ok = bool(
        len(tr)
        and len(va)
        and len(te)
        and (val_min - train_max) >= embargo_delta - 1e-12
        and (test_min - val_max) >= embargo_delta - 1e-12
    )
    if not embargo_ok:
        violations.append(
            f"Embargo delta ({embargo_delta}) violated: "
            f"train->val gap={val_min - train_max:.6g}, val->test gap={test_min - val_max:.6g}."
        )

    entity_disjoint_ok = True
    if require_entity_disjoint:
        if entity_ids is None:
            entity_disjoint_ok = False
            violations.append("require_entity_disjoint=True requires entity_ids to be supplied.")
        else:
            ent = np.asarray(entity_ids)
            tr_e = set(ent[tr].tolist())
            va_e = set(ent[va].tolist())
            te_e = set(ent[te].tolist())
            ov_tv = tr_e & va_e
            ov_tt = tr_e & te_e
            ov_vt = va_e & te_e
            if ov_tv or ov_tt or ov_vt:
                entity_disjoint_ok = False
                violations.append(
                    f"Entity leakage detected across splits: "
                    f"|train∩val|={len(ov_tv)}, |train∩test|={len(ov_tt)}, |val∩test|={len(ov_vt)}."
                )

    passed = not violations
    report = LeakageReport(
        passed=passed,
        chronological_ok=chronological_ok,
        embargo_ok=embargo_ok,
        index_disjoint_ok=index_disjoint_ok,
        entity_disjoint_ok=entity_disjoint_ok,
        embargo_delta=float(embargo_delta),
        train_max_ts=train_max,
        val_min_ts=val_min,
        val_max_ts=val_max,
        test_min_ts=test_min,
        violations=tuple(violations),
    )

    if raise_on_failure and not passed:
        raise LeakageError("Split failed anti-leakage verification: " + " | ".join(violations))
    return report


def validate_point_in_time(
    feature_timestamps: Sequence[Any],
    event_timestamps: Sequence[Any],
    raise_on_failure: bool = True,
) -> tuple[bool, list[int]]:
    """Verify strict point-in-time causality: every feature timestamp must be <= event timestamp."""
    f_ts = to_numeric_timestamps(feature_timestamps)
    e_ts = to_numeric_timestamps(event_timestamps)
    if len(f_ts) != len(e_ts):
        raise ValueError("feature_timestamps and event_timestamps must have identical length")
    bad_idx = np.where(f_ts > e_ts)[0].tolist()
    if bad_idx and raise_on_failure:
        raise LeakageError(
            f"Point-in-time lookahead violation on {len(bad_idx)} rows (first 5 indices: {bad_idx[:5]})."
        )
    return len(bad_idx) == 0, bad_idx
