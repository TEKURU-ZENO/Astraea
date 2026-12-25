"""Machine-readable dataset catalog with licensing, modality, and non-interchangeability tags."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class DatasetSpec(BaseModel):
    """Metadata and governance specification for a benchmark dataset or data source."""

    dataset_id: str
    name: str
    primary_engines: list[str]
    modality: Literal["tabular", "temporal_tabular", "temporal_graph", "macro_timeseries", "multimodal"]
    is_synthetic: bool
    is_anonymized: bool
    license_summary: str
    redistribution_allowed: bool
    requires_registration: bool = False
    supports_entity_disjoint_split: bool = False
    supports_chronological_split: bool = True
    benchmark_protocol_group: str
    known_limitations: list[str] = Field(default_factory=list)


DATASET_CATALOG: dict[str, DatasetSpec] = {
    "ecc_fraud": DatasetSpec(
        dataset_id="ecc_fraud",
        name="European Credit Card Fraud (ULB)",
        primary_engines=["engine_01_fraud"],
        modality="temporal_tabular",
        is_synthetic=False,
        is_anonymized=True,
        license_summary="DbCL v1.0 (academic/research with attribution)",
        redistribution_allowed=False,
        supports_entity_disjoint_split=False,
        benchmark_protocol_group="fraud_tabular_micro",
        known_limitations=[
            "Only 48 hours of transactions; no seasonal drift",
            "PCA-transformed features (V1-V28) prevent semantic explainability and entity graphs",
        ],
    ),
    "ieee_cis_fraud": DatasetSpec(
        dataset_id="ieee_cis_fraud",
        name="IEEE-CIS Payment Fraud Detection",
        primary_engines=["engine_01_fraud", "engine_02_crime_network", "engine_07_bayesian"],
        modality="temporal_tabular",
        is_synthetic=False,
        is_anonymized=True,
        license_summary="Kaggle Competition Rules (research use only; verify terms)",
        redistribution_allowed=False,
        requires_registration=True,
        supports_entity_disjoint_split=True,
        benchmark_protocol_group="fraud_payment_temporal",
        known_limitations=[
            "High missingness in identity/device attributes",
            "Card/entity proxy leakage occurs if split randomly instead of chronologically",
        ],
    ),
    "home_credit_default": DatasetSpec(
        dataset_id="home_credit_default",
        name="Home Credit Default Risk",
        primary_engines=["engine_03_credit_risk", "engine_07_bayesian"],
        modality="tabular",
        is_synthetic=False,
        is_anonymized=True,
        license_summary="Kaggle Competition Rules (research use only)",
        redistribution_allowed=False,
        requires_registration=True,
        supports_entity_disjoint_split=True,
        supports_chronological_split=False,
        benchmark_protocol_group="credit_retail_static",
        known_limitations=[
            "Main application table lacks explicit calendar timestamps for macro alignment",
        ],
    ),
    "home_credit_stability": DatasetSpec(
        dataset_id="home_credit_stability",
        name="Home Credit Credit Risk Model Stability",
        primary_engines=["engine_03_credit_risk", "engine_06_adversarial", "engine_07_bayesian"],
        modality="temporal_tabular",
        is_synthetic=False,
        is_anonymized=True,
        license_summary="Kaggle Competition Rules (research use only)",
        redistribution_allowed=False,
        requires_registration=True,
        supports_entity_disjoint_split=True,
        benchmark_protocol_group="credit_temporal_stability",
        known_limitations=[
            "Relative week index (WEEK_NUM) rather than calendar dates",
        ],
    ),
    "taiwan_credit_default": DatasetSpec(
        dataset_id="taiwan_credit_default",
        name="Default of Credit Card Clients (Taiwan UCI / OpenML 42477)",
        primary_engines=["engine_03_credit_risk", "engine_05_causal", "engine_07_bayesian"],
        modality="temporal_tabular",
        is_synthetic=False,
        is_anonymized=True,
        license_summary="CC BY 4.0 (UCI ML Repository / Yeh & Lien 2009)",
        redistribution_allowed=True,
        supports_entity_disjoint_split=True,
        supports_chronological_split=False,
        benchmark_protocol_group="credit_retail_panel_6m",
        known_limitations=[
            "Single-bank Taiwan portfolio (2005); 6-month billing/repayment panel without external macro dates",
        ],
    ),
    "dgraph_fin": DatasetSpec(
        dataset_id="dgraph_fin",
        name="DGraph-Fin Dynamic Financial Graph",
        primary_engines=["engine_02_crime_network", "engine_01_fraud", "engine_11_affm"],
        modality="temporal_graph",
        is_synthetic=False,
        is_anonymized=True,
        license_summary="Academic Research License (non-commercial; registration required)",
        redistribution_allowed=False,
        requires_registration=True,
        supports_entity_disjoint_split=True,
        benchmark_protocol_group="graph_financial_dynamic",
        known_limitations=[
            "~67% background/unlabeled nodes; requires semi-supervised evaluation care",
        ],
    ),
    "paysim": DatasetSpec(
        dataset_id="paysim",
        name="PaySim Synthetic Mobile Money Transactions",
        primary_engines=["engine_01_fraud", "engine_02_crime_network", "engine_12_simulation"],
        modality="temporal_graph",
        is_synthetic=True,
        is_anonymized=True,
        license_summary="CC BY-SA 4.0 (attribution required)",
        redistribution_allowed=True,
        supports_entity_disjoint_split=True,
        benchmark_protocol_group="fraud_synthetic_flow",
        known_limitations=[
            "Stylized synthetic fraud logic; balance delta features can trivially leak labels",
            "Never report PaySim metrics as real-world fraud detection proof",
        ],
    ),
    "elliptic_bitcoin": DatasetSpec(
        dataset_id="elliptic_bitcoin",
        name="Elliptic Bitcoin Illicit Transaction Network",
        primary_engines=["engine_02_crime_network", "engine_06_adversarial"],
        modality="temporal_graph",
        is_synthetic=False,
        is_anonymized=True,
        license_summary="Open research terms with attribution (Elliptic / MIT-IBM)",
        redistribution_allowed=False,
        supports_entity_disjoint_split=True,
        benchmark_protocol_group="graph_crypto_temporal_shift",
        known_limitations=[
            "Sharp distribution shift around timestep 43 (dark-market shutdown)",
            "~77% nodes have unknown labels",
        ],
    ),
    "fred_macro": DatasetSpec(
        dataset_id="fred_macro",
        name="FRED Macroeconomic & Financial Time Series",
        primary_engines=["engine_04_econometrics", "engine_05_causal", "engine_08_systemic_risk"],
        modality="macro_timeseries",
        is_synthetic=False,
        is_anonymized=False,
        license_summary="Federal Reserve Bank of St. Louis terms (verify proprietary third-party series)",
        redistribution_allowed=False,
        benchmark_protocol_group="macro_us_official",
        known_limitations=[
            "Revised macro series can introduce lookahead bias unless vintage-aligned (ALFRED)",
        ],
    ),
    "bis_stats": DatasetSpec(
        dataset_id="bis_stats",
        name="BIS Credit & Banking Statistics",
        primary_engines=["engine_04_econometrics", "engine_08_systemic_risk"],
        modality="macro_timeseries",
        is_synthetic=False,
        is_anonymized=False,
        license_summary="BIS Open Statistical Terms with attribution",
        redistribution_allowed=True,
        benchmark_protocol_group="macro_global_systemic",
        known_limitations=["Quarterly reporting frequency for several banking aggregates"],
    ),
    "world_bank_open": DatasetSpec(
        dataset_id="world_bank_open",
        name="World Bank Open Data",
        primary_engines=["engine_04_econometrics"],
        modality="macro_timeseries",
        is_synthetic=False,
        is_anonymized=False,
        license_summary="CC BY 4.0",
        redistribution_allowed=True,
        benchmark_protocol_group="macro_global_development",
        known_limitations=["Primarily annual frequency; low-frequency structural context"],
    ),
    "cfpb_public": DatasetSpec(
        dataset_id="cfpb_public",
        name="CFPB Public Consumer & Lending Datasets",
        primary_engines=["engine_03_credit_risk", "engine_10_governance"],
        modality="temporal_tabular",
        is_synthetic=False,
        is_anonymized=True,
        license_summary="US Public Domain",
        redistribution_allowed=True,
        benchmark_protocol_group="credit_fairness_public",
        known_limitations=["Aggregate/binned geographic and demographic attributes"],
    ),
    "rbi_public": DatasetSpec(
        dataset_id="rbi_public",
        name="RBI Public Banking & Macroeconomic Statistics (DBIE)",
        primary_engines=["engine_04_econometrics", "engine_08_systemic_risk"],
        modality="macro_timeseries",
        is_synthetic=False,
        is_anonymized=False,
        license_summary="RBI DBIE public data terms with attribution",
        redistribution_allowed=False,
        benchmark_protocol_group="macro_india_banking",
        known_limitations=["Mixed monthly/quarterly series requiring alignment"],
    ),
    "astraea_synth_v1": DatasetSpec(
        dataset_id="astraea_synth_v1",
        name="ASTRAEA Coupled Multi-Scale Synthetic Financial World v1",
        primary_engines=[
            "engine_01_fraud",
            "engine_02_crime_network",
            "engine_03_credit_risk",
            "engine_04_econometrics",
            "engine_05_causal",
            "engine_08_systemic_risk",
            "engine_11_affm",
            "engine_12_simulation",
        ],
        modality="multimodal",
        is_synthetic=True,
        is_anonymized=True,
        license_summary="Internal ASTRAEA Deterministic Generator",
        redistribution_allowed=True,
        supports_entity_disjoint_split=True,
        benchmark_protocol_group="astraea_coupled_synthetic",
        known_limitations=[
            "Synthetic ground truth for controlled causal, contagion, and multi-task validation only",
        ],
    ),
}


def get_dataset_spec(dataset_id: str) -> DatasetSpec:
    if dataset_id not in DATASET_CATALOG:
        raise KeyError(
            f"Dataset '{dataset_id}' is not registered in DATASET_CATALOG. "
            "Complete dataset licensing review before benchmarking."
        )
    return DATASET_CATALOG[dataset_id]


def list_datasets() -> list[DatasetSpec]:
    return list(DATASET_CATALOG.values())
