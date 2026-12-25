"""Schema validation and Data Quality Engine for P1 Financial Data Plane."""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

from pydantic import BaseModel, Field, ValidationError

from data.contracts.entities import CANONICAL_SCHEMA_REGISTRY, CanonicalRecord


class DataContractViolation(BaseModel):
    row_index: int
    field: str
    message: str


class QualityReport(BaseModel):
    """Structured data quality assessment returned on every batch ingestion."""

    table_name: str
    total_records: int
    valid_records: int
    invalid_records: int
    duplicate_record_ids: int
    referential_violations: int
    null_rates: dict[str, float] = Field(default_factory=dict)
    violations: list[DataContractViolation] = Field(default_factory=list)
    passed: bool


class DataQualityEngine:
    """Validates raw financial batches against canonical Pydantic contracts and integrity rules."""

    def __init__(self, max_error_rate: float = 0.0) -> None:
        self.max_error_rate = max_error_rate

    def validate_batch(
        self,
        table_name: str,
        records: Sequence[dict[str, Any] | CanonicalRecord],
        known_account_ids: set[str] | None = None,
    ) -> tuple[list[CanonicalRecord], QualityReport]:
        if table_name not in CANONICAL_SCHEMA_REGISTRY:
            raise KeyError(f"Unknown canonical table '{table_name}'")

        model_cls = CANONICAL_SCHEMA_REGISTRY[table_name]
        valid_models: list[CanonicalRecord] = []
        violations: list[DataContractViolation] = []
        seen_record_ids: Counter[str] = Counter()
        null_counts: Counter[str] = Counter()
        all_keys: set[str] = set()
        ref_violations = 0

        for idx, raw in enumerate(records):
            raw_dict = raw.model_dump() if isinstance(raw, CanonicalRecord) else dict(raw)
            for k, v in raw_dict.items():
                all_keys.add(k)
                if v is None:
                    null_counts[k] += 1

            try:
                model = (
                    raw
                    if isinstance(raw, model_cls)
                    else model_cls.model_validate(raw_dict)
                )
            except ValidationError as exc:
                for err in exc.errors():
                    loc = ".".join(str(part) for part in err["loc"])
                    violations.append(
                        DataContractViolation(row_index=idx, field=loc, message=err["msg"])
                    )
                continue

            rec_id = model.provenance.record_id
            seen_record_ids[rec_id] += 1
            if seen_record_ids[rec_id] > 1:
                violations.append(
                    DataContractViolation(
                        row_index=idx,
                        field="provenance.record_id",
                        message=f"Duplicate record_id '{rec_id}'",
                    )
                )
                continue

            if table_name == "transactions" and known_account_ids is not None:
                src = getattr(model, "source_account_id")
                dst = getattr(model, "target_account_id")
                if src not in known_account_ids or dst not in known_account_ids:
                    ref_violations += 1
                    violations.append(
                        DataContractViolation(
                            row_index=idx,
                            field="source_account_id/target_account_id",
                            message=f"Referential integrity failed for ({src}, {dst})",
                        )
                    )
                    continue

            valid_models.append(model)

        total = len(records)
        duplicate_count = sum(c - 1 for c in seen_record_ids.values() if c > 1)
        invalid = total - len(valid_models)
        null_rates = {k: (null_counts[k] / total if total else 0.0) for k in sorted(all_keys)}
        error_rate = (invalid / total) if total > 0 else 0.0
        passed = error_rate <= self.max_error_rate and duplicate_count == 0 and ref_violations == 0

        report = QualityReport(
            table_name=table_name,
            total_records=total,
            valid_records=len(valid_models),
            invalid_records=invalid,
            duplicate_record_ids=duplicate_count,
            referential_violations=ref_violations,
            null_rates=null_rates,
            violations=violations,
            passed=passed,
        )
        return valid_models, report
