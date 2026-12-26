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
| **Phase 4** | Engine 03 — Quantitative Credit Risk Intelligence (Logistic/Probit/XGBoost/NAM PD, PIT/TTC, CoxPH/DeepSurv/Competing Risks, Migration, IFRS 9 ECL vs Basel IRB) | Months 8–11 | **Completed (v1)** |
| **Phase 5** | Engines 04 & 05 — Macroeconomic Econometrics (VAR/BVAR/GARCH/Markov/DFM/Local Projections) & Causal AI (SCM/DML/2SLS/DiD/PC Discovery) | Months 10–14 | **Completed (v1)** |
| **Phase 6** | Engines 06 & 07 — Adversarial AI (CVaR/Group-DRO, PSI/Page-Hinkley, Mahalanobis OOD, Poisoning, Evasion, Multi-Agent Sim) & Bayesian AI (BNN, Deep Ensembles, MC Dropout, GP, Split Conformal, ACI, Selective Intelligence) | Months 13–17 | **Completed (v1)** |
| **Phase 7** | Engine 11 — ASTRAEA Financial Foundation Model (AFFM: Temporal Transformer + PyG Graph + Tabular + Document Encoders, Cross-Modal Fusion, Probabilistic Bottleneck, SSL Pretraining, PCGrad Negative-Transfer Audit) | Months 15–21 | **Completed (v1)** |
| **Phase 8** | Engine 08 — Portfolio & Systemic Risk Intelligence (Gaussian & Student-t Copulas, Merton DD, CIR Intensity, EVT-GPD, Kupiec/Christoffersen Backtesting, Reverse Stress, Eisenberg-Noe Clearing & DebtRank Contagion) | Months 18–22 | **Completed (v1)** |
| **Phase 9** | Engines 09 & 12 — Decision Optimization (HiGHS MILP, Pareto Frontier, LinUCB Bandit, Primal-Dual Constrained RL, Active Learning) & Financial Digital Twin (Multi-Agent Counterfactual Lab) | Months 20–24 | **Completed (v1)** |
| **Phase 10** | Production Integration, Multi-Scale Orchestrator, Engine 10 XAI/Fairness/RBAC/Privacy, FastAPI Gateway, Prometheus Metrics, Docker & Command Centre UI | Months 23–27 | **Completed (v1)** |
| **Phase 11** | Scientific Validation, Central Model A/B/C/D Flagship Ablations, Holm-Bonferroni Significance & Publication Release (`ASTRAEA Research Release v1`) | Months 27–30 | **Completed (v1)** |

---

## Core Phase 0 Artifacts

- **Master Specification:** [ASTRAEA_Research_Specification_v1.md](docs/specifications/ASTRAEA_Research_Specification_v1.md)
- **Mathematical Formulations:** [mathematical_formulations.md](docs/research/mathematical_formulations.md)
- **Dataset Licensing & Registry:** [dataset_licensing_and_registry.md](docs/research/dataset_licensing_and_registry.md)
- **Benchmark & Scientific Control Protocol:** [benchmark_protocol.md](docs/research/benchmark_protocol.md)
- **System Architecture (7 Planes & Local-First Swap Interfaces):** [system_architecture.md](docs/architecture/system_architecture.md)
- **Phase 1–3 Real-World Benchmark Report:** [phase1_to_3_benchmark_report.md](docs/research/phase1_to_3_benchmark_report.md)
- **Phase 4–5 Real-World Benchmark Report:** [phase4_to_5_benchmark_report.md](docs/research/phase4_to_5_benchmark_report.md)
- **Phase 6 Real-World Benchmark Report:** [phase6_benchmark_report.md](docs/research/phase6_benchmark_report.md)
- **Phase 7 AFFM Real-World Benchmark Report:** [phase7_affm_benchmark_report.md](docs/research/phase7_affm_benchmark_report.md)
- **Phase 8 Systemic Risk Real-World Benchmark Report:** [phase8_systemic_benchmark_report.md](docs/research/phase8_systemic_benchmark_report.md)
- **Phase 9 Decision Optimization & Digital Twin Report:** [phase9_decision_sim_benchmark_report.md](docs/research/phase9_decision_sim_benchmark_report.md)
- **Phase 11 Flagship Model A–D Ablation & Governance Report:** [phase11_ablation_benchmark_report.md](docs/research/phase11_ablation_benchmark_report.md)
- **ASTRAEA v1 Frozen Baseline & Discrepancy Reconciliation:** [ASTRAEA_v1_FROZEN_BASELINE.md](docs/research/ASTRAEA_v1_FROZEN_BASELINE.md)
- **ASBP-2 Scientific Benchmark Protocol v2:** [ASBP2.md](research/benchmarks/protocol/ASBP2.md) · [statistical_policy.yaml](research/benchmarks/protocol/statistical_policy.yaml) · [acceptance_gates.yaml](research/benchmarks/protocol/acceptance_gates.yaml)
- **ASTRAEA v2 Confirmatory Scoreboard & Release Report:** [asbp2_scoreboard.md](research/benchmarks/reports/release_report/asbp2_scoreboard.md) · [ASTRAEA_v2_Release_Report.md](docs/research/ASTRAEA_v2_Release_Report.md)
- **Published Machine-Readable Benchmark Results:** [benchmark_summary.json](research/benchmarks/results/benchmark_summary.json) · [benchmark_ledger.jsonl](research/benchmarks/results/benchmark_ledger.jsonl) · [audit_trail.jsonl](research/benchmarks/results/audit_trail.jsonl)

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
python -m astraea benchmark --confirmatory --bootstrap 2000
python -m astraea export-results

# Real-world Phase 2–11 benchmarks & flagship Model A–D ablation (auto-caches into git-ignored data/raw/)
python -m research.experiments.real_world_phase2_ecc
python -m research.experiments.real_world_phase3_elliptic
python -m research.experiments.real_world_phase4_credit
python -m research.experiments.real_world_phase5_macro_causal
python -m research.experiments.real_world_phase6_bayesian_adversarial
python -m research.experiments.real_world_phase7_affm
python -m research.experiments.real_world_phase8_systemic
python -m research.experiments.real_world_phase9_decision_sim
python -m research.ablations.central_model_abcd_experiment

# Launch the Enterprise FastAPI Gateway & ASTRAEA Command Centre UI (http://localhost:8000)
uvicorn backend.api.app:app --reload
```

---

## Non-Negotiable Scientific & Governance Principles

1. **No raw accuracy vanity metrics:** Every engine is evaluated with domain-appropriate metrics (e.g., PR-AUC / Recall@K / false-positive cost for fraud; KS / AUC / Brier / ECE / horizon calibration for credit).
2. **Mandatory anti-leakage controls:** Chronological splits with embargo windows and entity-disjointness assertions enforced programmatically before recording results.
3. **Explicit prediction vs. decision separation:** Investigative alerts and risk scores are evidence signals, never unreviewable determinations of guilt or adverse credit action.
4. **Scope boundary:** ASTRAEA focuses on financial integrity, credit risk, and systemic stability—kept strictly separate from market microstructure / execution trading research (NEMESIS).
