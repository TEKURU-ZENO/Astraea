# ASTRAEA

**Adaptive System for Temporal Risk, Anomaly, Economic Analysis & Assurance**

> *Unified Temporal Financial Intelligence under Uncertainty*

ASTRAEA is a multi-scale quantitative AI research programme and engineering platform modeling financial activity across three interconnected scales—**Micro** (transactions, accounts, borrowers), **Meso** (fraud rings, entity networks, counterparty portfolios), and **Macro** (economic regimes, shocks, systemic contagion)—through **7 architectural planes** and **12 specialized intelligence engines**.

---

## Programme Status

| Phase | Scope | Target Window | Status |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Research Foundation, Math Formulations, Benchmark Protocol, Reproducibility & Governance Core | Months 1–2 | **Completed (v1)** |
| **Phase 1** | Financial Data Plane (Canonical Schemas, Validation, Entity Resolution, Real Dataset Adapters, PIT Feature Store) | Months 2–4 | **Completed (v1)** |
| **Phase 2** | Engine 01 — Financial Fraud Intelligence (XGBoost, HistGBDT, TCN, VAE/IsoForest Zero-Day, Real ECC OOT Benchmark) | Months 4–6 | **Completed (v1)** |
| **Phase 3** | Engine 02 — Financial Crime Network Intelligence (Temporal Graph, Money Flow, Louvain, PyG GraphSAGE/GATv2/TGN, Real Elliptic OOT Benchmark) | Months 6–9 | **Completed (v1)** |
| **Phase 4** | Engine 03 — Quantitative Credit Risk Intelligence (PD/LGD/EAD/ECL/Survival) | Months 8–11 | Next |
| **Phase 5** | Engines 04 & 05 — Macroeconomic Econometrics & Causal Intelligence | Months 10–14 | Planned |
| **Phase 6** | Engines 06 & 07 — Adversarial & Bayesian Uncertainty Intelligence | Months 13–17 | Planned |
| **Phase 7** | Engine 11 — ASTRAEA Financial Foundation Model (AFFM) | Months 15–21 | Planned |
| **Phase 8** | Engine 08 — Portfolio & Systemic Risk Contagion | Months 18–22 | Planned |
| **Phase 9** | Engines 09 & 12 — Decision Optimization & Financial Simulation Lab | Months 20–24 | Planned |
| **Phase 10** | Production Integration, API Gateway & Command Centre | Months 23–27 | Planned |
| **Phase 11** | Scientific Validation, Ablations & Publication | Months 27–30 | Planned |

---

## Core Phase 0 Artifacts

- **Master Specification:** [ASTRAEA_Research_Specification_v1.md](docs/specifications/ASTRAEA_Research_Specification_v1.md)
- **Mathematical Formulations:** [mathematical_formulations.md](docs/research/mathematical_formulations.md)
- **Dataset Licensing & Registry:** [dataset_licensing_and_registry.md](docs/research/dataset_licensing_and_registry.md)
- **Benchmark & Scientific Control Protocol:** [benchmark_protocol.md](docs/research/benchmark_protocol.md)
- **System Architecture (7 Planes & Local-First Swap Interfaces):** [system_architecture.md](docs/architecture/system_architecture.md)
- **Phase 1–3 Real-World Benchmark Report:** [phase1_to_3_benchmark_report.md](docs/research/phase1_to_3_benchmark_report.md)

---

## Repository Structure

```text
ASTRAEA/
├── astraea/            # Core runtime: config, reproducibility, plane protocols, CLI
├── apps/               # P7 Experience: web, investigation-dashboard, research-workbench
├── backend/            # API gateway, orchestration, identity, workflows
├── data/               # P1 Data Plane: ingestion, validation, contracts, entity resolution, synthetic gen, provenance
├── knowledge/          # P2 Knowledge Plane: entity graph, temporal graph, graph features, entity linking
├── models/             # P3 & P4 Intelligence: Engines 01–11 (fraud, crime_network, credit_risk, ..., foundation_model)
├── simulation/         # Engine 12: Financial Digital Twin, agents, shocks, contagion
├── research/           # Hypotheses, experiments, benchmark ledger, statistical controls, dataset catalog, ablations
├── infrastructure/     # Swappable storage, streaming, model serving, monitoring, deployment
├── governance/         # Continuous P6 Governance: tamper-evident audit ledger, model registry, policy gates, fairness
├── tests/              # Unit, integration, scientific, robustness, and performance test suites
└── docs/               # Specifications, research documentation, architecture, operations
```

---

## Quickstart (Local-First Stack)

Verify Phase 0–3 tests, CLI status, and real-world out-of-time benchmarks:

```powershell
python -m pytest -v
python -m astraea status
python -m astraea audit-verify

# Real-world Phase 2 & Phase 3 chronological OOT benchmarks (auto-caches into git-ignored data/raw/)
python -m research.experiments.real_world_phase2_ecc
python -m research.experiments.real_world_phase3_elliptic
```

---

## Non-Negotiable Scientific & Governance Principles

1. **No raw accuracy vanity metrics:** Every engine is evaluated with domain-appropriate metrics (e.g., PR-AUC / Recall@K / false-positive cost for fraud; KS / AUC / Brier / ECE / horizon calibration for credit).
2. **Mandatory anti-leakage controls:** Chronological splits with embargo windows and entity-disjointness assertions enforced programmatically before recording results.
3. **Explicit prediction vs. decision separation:** Investigative alerts and risk scores are evidence signals, never unreviewable determinations of guilt or adverse credit action.
4. **Scope boundary:** ASTRAEA focuses on financial integrity, credit risk, and systemic stability—kept strictly separate from market microstructure / execution trading research (NEMESIS).
