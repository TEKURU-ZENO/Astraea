"""Canonical Financial Entity Model (Section 6.3) with mandatory provenance contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from astraea.interfaces import ProvenanceMetadata


class CanonicalRecord(BaseModel):
    """Base contract for every canonical ASTRAEA financial record."""

    provenance: ProvenanceMetadata


class FinancialEntity(CanonicalRecord):
    entity_id: str
    entity_type: Literal["individual", "business", "merchant", "institution"]
    legal_name: str
    aliases: list[str] = Field(default_factory=list)
    country: str = "IN"
    tax_id_hash: str | None = None
    sector: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)


class Customer(CanonicalRecord):
    customer_id: str
    entity_id: str
    full_name: str
    segment: Literal["retail", "sme", "corporate", "hnw"] = "retail"
    kyc_verified: bool = True
    email_hash: str | None = None
    phone_hash: str | None = None
    address_hash: str | None = None
    device_ids: list[str] = Field(default_factory=list)
    monthly_income: float = Field(default=0.0, ge=0.0)


class Account(CanonicalRecord):
    account_id: str
    entity_id: str
    customer_id: str | None = None
    institution_id: str
    account_type: Literal["checking", "savings", "credit", "merchant", "wallet", "corporate"]
    currency: str = "USD"
    opened_at: datetime
    status: Literal["active", "dormant", "frozen", "closed"] = "active"
    balance: float = 0.0


class Merchant(CanonicalRecord):
    merchant_id: str
    entity_id: str
    mcc_code: str
    category: str
    country: str = "US"
    registered_at: datetime


class Transaction(CanonicalRecord):
    transaction_id: str
    source_account_id: str
    target_account_id: str
    source_entity_id: str
    target_entity_id: str
    merchant_id: str | None = None
    amount: float = Field(..., gt=0.0)
    currency: str = "USD"
    channel: Literal["card", "wire", "ach", "upi", "wallet", "internal"] = "card"
    device_id: str | None = None
    ip_hash: str | None = None
    geo_country: str = "US"
    is_fraud_label: int | None = Field(default=None, ge=0, le=1)
    fraud_category: str | None = None

    @field_validator("target_account_id")
    @classmethod
    def _distinct_accounts(cls, v: str, info: Any) -> str:
        src = info.data.get("source_account_id")
        if src is not None and v == src:
            raise ValueError("source_account_id and target_account_id must be distinct")
        return v


class Loan(CanonicalRecord):
    loan_id: str
    borrower_entity_id: str
    account_id: str
    lender_institution_id: str
    principal_amount: float = Field(..., gt=0.0)
    interest_rate: float = Field(..., ge=0.0, le=1.0)
    term_months: int = Field(..., gt=0)
    originated_at: datetime
    collateral_value: float = Field(default=0.0, ge=0.0)
    status: Literal["current", "delinquent", "default", "paid_off"] = "current"
    is_default_label: int | None = Field(default=None, ge=0, le=1)


class Repayment(CanonicalRecord):
    repayment_id: str
    loan_id: str
    account_id: str
    due_timestamp: datetime
    paid_timestamp: datetime | None = None
    amount_due: float = Field(..., gt=0.0)
    amount_paid: float = Field(..., ge=0.0)
    days_past_due: int = Field(default=0, ge=0)


class FinancialInstitution(CanonicalRecord):
    institution_id: str
    entity_id: str
    name: str
    institution_type: Literal["bank", "nbfc", "fintech", "clearinghouse", "insurer"] = "bank"
    jurisdiction: str = "US"
    tier1_capital: float = Field(default=0.0, ge=0.0)
    total_assets: float = Field(default=0.0, ge=0.0)


class Counterparty(CanonicalRecord):
    counterparty_id: str
    source_entity_id: str
    target_entity_id: str
    relationship_type: Literal[
        "supplier",
        "shared_ownership",
        "shared_device",
        "shared_address",
        "guarantor",
        "lending_exposure",
        "common_counterparty",
    ]
    exposure_amount: float = Field(default=0.0, ge=0.0)
    shared_attribute: str | None = None


class EconomicIndicator(CanonicalRecord):
    indicator_id: str
    series_code: str
    jurisdiction: str = "US"
    value: float
    period_start: datetime
    period_end: datetime
    release_timestamp: datetime
    is_revised: bool = False


class RiskExposure(CanonicalRecord):
    exposure_id: str
    institution_id: str
    obligor_entity_id: str
    ead: float = Field(..., ge=0.0)
    pd_estimate: float = Field(..., ge=0.0, le=1.0)
    lgd_estimate: float = Field(..., ge=0.0, le=1.0)
    sector: str = "general"
    maturity_months: int = Field(default=12, gt=0)


class InvestigationCase(CanonicalRecord):
    case_id: str
    primary_entity_id: str
    linked_entity_ids: list[str] = Field(default_factory=list)
    trigger_engine: str
    priority_score: float = Field(..., ge=0.0, le=1.0)
    status: Literal["open", "in_review", "escalated", "closed_confirmed", "closed_false_positive"] = "open"
    assigned_investigator: str | None = None
    disposition_notes: str = ""


CANONICAL_SCHEMA_REGISTRY: dict[str, type[CanonicalRecord]] = {
    "financial_entities": FinancialEntity,
    "customers": Customer,
    "accounts": Account,
    "merchants": Merchant,
    "transactions": Transaction,
    "loans": Loan,
    "repayments": Repayment,
    "financial_institutions": FinancialInstitution,
    "counterparties": Counterparty,
    "economic_indicators": EconomicIndicator,
    "risk_exposures": RiskExposure,
    "investigation_cases": InvestigationCase,
}
