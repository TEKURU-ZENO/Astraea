# ASTRAEA Research Specification v1.0

**Programme:** ASTRAEA — *Adaptive System for Temporal Risk, Anomaly, Economic Analysis & Assurance*  
**Milestone:** Phase 0 Deliverable (`ASTRAEA Research Specification v1`)  
**Central Research Thesis:** *Unified Temporal Financial Intelligence under Uncertainty*  
**Status:** Active Baseline Specification  

---

## 1. Executive Thesis and Scientific Identity

Conventional financial AI pipelines solve isolated point problems—binary transaction classification, static bureau credit scoring, or disconnected macroeconomic stress spreadsheets. Those systems fail to capture the structural reality of financial risk: **financial behavior is temporal, relational, uncertain, adversarial, and coupled across scales**.

ASTRAEA establishes a unified quantitative AI research programme built around a single falsifiable scientific thesis:

> **Thesis:** A shared temporal-relational representation of financial entities, combined with calibrated probabilistic inference, causal attribution, and decision-theoretic optimization, produces measurable, statistically significant gains over isolated single-task baselines in early financial crime discovery, dynamic credit risk prediction, and systemic risk propagation—without inducing uncontrolled negative transfer.

### 1.1 Strategic Boundaries & Non-Goals

1. **ASTRAEA vs. NEMESIS:** ASTRAEA exclusively investigates financial integrity, creditworthiness, macroeconomic credit sensitivity, and systemic risk propagation. Market microstructure, order-book dynamics, execution algorithms, and alpha-generation trading belong strictly to a separate programme (NEMESIS).
2. **Evidence vs. Verdict:** ASTRAEA outputs calibrated probabilities, uncertainty intervals, causal hypotheses (conditional on explicit identification assumptions), and prioritized investigative evidence. It never autonomously establishes criminal guilt or issues unreviewable adverse credit decisions.
3. **Accounting ECL vs. Regulatory Capital:** Credit risk outputs explicitly distinguish Point-in-Time (PIT) probability of default from Through-the-Cycle (TTC) PD, and distinguish IFRS 9 expected credit loss (ECL) accounting estimation from Basel regulatory unexpected-loss capital models.
4. **Synthetic Realism Discipline:** Engine 12 (Financial Digital Twin) is a controlled laboratory with known ground truth for testing causal recovery, contagion mechanics, and adversarial adaptation—never a claim of replicating the full real-world economy.

---

## 2. Three-Scale Financial Intelligence Model

ASTRAEA models financial risk across three coupled scales:

| Scale | Domain Objects | Core Risk Phenomena | Primary Engines |
| :--- | :--- | :--- | :--- |
| **Level 1 — Micro** | Transactions, accounts, customers, borrowers, merchants | Payment/identity/loan/merchant fraud, account takeover, borrower PD/LGD/EAD, repayment trajectory | Engines 01, 03, 07 |
| **Level 2 — Meso** | Entity graphs, shared devices/IPs/owners, counterparties, lending portfolios | Coordinated fraud rings, money laundering layering/cycles, shared-counterparty deterioration, concentration risk | Engines 02, 06, 08, 09 |
| **Level 3 — Macro** | Macroeconomic indicators, industry sectors, financial institutions, regimes | Rate/inflation/recession shocks, regime shifts, correlated portfolio defaults, institutional contagion | Engines 04, 05, 08, 12 |

**Cross-Scale Reasoning Chain:**  
A micro-level shift (e.g., revenue instability or anomalous payment velocity) triggers behavioral scoring (Engine 01/03) -> meso-level neighborhood check detects correlated counterparty distress or coordinated device/flow rings (Engine 02) -> macro-level econometric regime check separates idiosyncratic vs. sector-wide shocks (Engine 04) -> causal engine tests competing explanations under explicit identification assumptions (Engine 05) -> Bayesian layer quantifies epistemic vs. aleatoric uncertainty and enforces abstention when evidence is weak (Engine 07) -> portfolio engine propagates exposure loss distributions (Engine 08) -> decision engine allocates finite investigator capacity by expected utility (Engine 09) -> governance layer audits provenance, explanations, fairness, and human sign-off (Engine 10).

---

## 3. Flagship Research Questions & Falsifiable Hypotheses

| ID | Research Question | Falsifiable Hypothesis | Primary Evaluation Criteria |
| :--- | :--- | :--- | :--- |
| **RQ1** | Can temporal heterogeneous graph learning improve early financial crime discovery over tabular & static graph baselines? | **H1:** Incorporating temporal edge evolution and heterogeneous entity neighborhoods yields statistically significant gains in PR-AUC, Recall@K, and detection lead time on out-of-time splits. | PR-AUC, Recall@K, detection lead time, paired bootstrap CI |
| **RQ2** | Can a shared multi-scale temporal financial representation (AFFM) improve downstream fraud and credit tasks without harmful negative transfer? | **H2:** Self-supervised + multi-task temporal-relational representations with task-specific heads outperform isolated single-task baselines on cross-task transfer and low-label regimes while keeping negative transfer bounded. | Transfer delta vs. Model A, negative transfer matrix, OOT calibration |
| **RQ3** | Can causal and dynamic credit models separate borrower-specific deterioration from macroeconomic shocks more accurately than purely correlational models? | **H3:** Structural/DML causal credit models combined with dynamic survival hazards achieve lower counterfactual error in controlled synthetic worlds and better OOT PD calibration across macro regime shifts. | Counterfactual RMSE/PEHE (sim), horizon Brier/ECE across regimes, C-index |
| **RQ4** | Can uncertainty-aware selective prediction and decision-theoretic prioritization reduce operational false-positive cost under fixed investigator budgets? | **H4:** Combining calibrated epistemic/aleatoric uncertainty, conformal abstention, and expected-utility ILP/bandit allocation achieves higher expected loss prevented per investigator hour than fixed-threshold ranking. | Expected utility under budget $B$, risk-coverage AUC, false-positive cost |
| **RQ5** | Can network-aware stress propagation improve tail-risk quantification and adversarial resilience under evolving threats? | **H5:** Coupling copula credit portfolios with counterparty contagion graphs and DRO/continual adaptation improves tail-risk backtesting (ES exceedance) and maintains PR-AUC under synthetic adversarial drift. | ES backtest p-value, recovery time under drift, adversarial PR-AUC degradation |

---

## 4. Central Flagship Experiment: Unified vs. Isolated Intelligence

The core scientific comparison governing ASTRAEA's validation programme tests whether unified financial intelligence genuinely beats isolated specialized systems:

| Experimental Arm | Architecture | Purpose |
| :--- | :--- | :--- |
| **Model A (Isolated Baseline)** | Independent task-specific models (GBDT/tabular for Fraud, logistic/Cox/GBDT for Credit, standalone VAR/copula for Risk) | Strong industry-grade non-unified reference |
| **Model B (Shared Representation)** | Shared temporal/tabular encoder + independent task-specific prediction heads | Isolates the marginal value of cross-task representation sharing |
| **Model C (Temporal Graph + Uncertainty)** | Shared temporal heterogeneous graph representation + calibrated Bayesian/conformal uncertainty head | Isolates relational topology + uncertainty calibration gains |
| **Model D (Full ASTRAEA)** | Model C + causal attribution (Engine 05) + decision-theoretic budget optimization (Engine 09) + contagion propagation (Engine 08) | Measures end-to-end decision utility, robustness, and cross-scale accuracy |

Every arm MUST be evaluated under identical chronological splits, embargo windows, entity-leakage controls, and paired significance tests (see [benchmark_protocol.md](../research/benchmark_protocol.md)).

---

## 5. Five Target PhD-Level Research Paper Tracks

1. **Paper 1 — Unified Temporal Financial Representations (AFFM):** Multimodal temporal-relational pretraining across transactions, repayment sequences, entity graphs, and macro series with explicit negative-transfer analysis.
2. **Paper 2 — Early Discovery of Coordinated Financial Crime:** Zero-day network anomaly discovery and temporal money-flow pattern extraction prior to confirmed node-level fraud labels.
3. **Paper 3 — Causal & Dynamic Credit Deterioration Modeling:** Separating idiosyncratic credit decay from macroeconomic shocks via dynamic survival modeling, local projections, and Double Machine Learning.
4. **Paper 4 — Adversarially Robust Financial Intelligence:** Distributionally robust optimization, drift/OOD detection, and continual adaptation benchmarked in a multi-agent adversarial financial simulator.
5. **Paper 5 — Uncertainty-Aware Financial Investigation Optimization:** Selective abstention via conformal/Bayesian uncertainty paired with budget-constrained expected utility optimization for financial crime & credit review.

**Flagship Synthesis Paper:** *ASTRAEA: A Unified Temporal-Graph and Probabilistic Framework for Financial Intelligence, Credit Risk and Systemic Risk Propagation.*

---

## 6. Seven Planes & Twelve Engines Traceability Matrix

| Engine / Capability | Plane | Primary Phase | Integration Phase | Governance & Validation |
| :--- | :--- | :---: | :---: | :---: |
| Canonical Data, Contracts, Entity Resolution, Provenance | P1 / P2 | Phase 1 | Phase 10 | Continuous (0–11) |
| Engine 01 — Financial Fraud Intelligence | P4 | Phase 2 | Phase 10 | Continuous (0–11) |
| Engine 02 — Financial Crime Network Intelligence | P2 / P4 | Phase 3 | Phase 10 | Continuous (0–11) |
| Engine 03 — Quantitative Credit Risk Intelligence | P4 | Phase 4 | Phase 10 | Continuous (0–11) |
| Engine 04 — Macroeconomic & Financial Econometrics | P4 | Phase 5 | Phase 10 | Continuous (0–11) |
| Engine 05 — Causal Financial Intelligence | P4 | Phase 5 | Phase 10 | Continuous (0–11) |
| Engine 06 — Adversarial Financial AI | P4 | Phase 6 | Phase 10 | Continuous (0–11) |
| Engine 07 — Bayesian Financial Decision Intelligence | P4 / P5 | Phase 6 | Phase 10 | Continuous (0–11) |
| Engine 11 — ASTRAEA Financial Foundation Model (AFFM) | P3 | Phase 7 | Phase 10 | Continuous (0–11) |
| Engine 08 — Portfolio & Systemic Risk Intelligence | P4 | Phase 8 | Phase 10 | Continuous (0–11) |
| Engine 09 — Intelligent Investigation & Decision Optimization | P5 | Phase 9 | Phase 10 | Continuous (0–11) |
| Engine 12 — Financial Simulation & Experimentation Lab | P4 | Phase 9 | Phase 10 | Continuous (0–11) |
| Engine 10 — Explainable, Responsible & Regulated AI | P6 | Phase 0–11 | Continuous | Continuous (0–11) |
| Command Centre, APIs & Research Workbench | P7 | Phase 1–2, 10 | Phase 10 | Continuous (0–11) |

---

## 7. Canonical Financial Domain Entities (Specification for Phase 1)

Every financial record across ASTRAEA must resolve into standardized canonical entities carrying mandatory provenance metadata (`record_id`, `event_timestamp`, `ingestion_timestamp`, `source_system`, `schema_version`, `confidence`, `lineage_id`, `access_classification`):

1. `FinancialEntity` (abstract supertype for resolved real-world actors)
2. `Customer`
3. `Account`
4. `Transaction`
5. `Merchant`
6. `Loan`
7. `Repayment`
8. `FinancialInstitution`
9. `Counterparty`
10. `EconomicIndicator`
11. `RiskExposure`
12. `InvestigationCase`

---

## 8. Phase 0 Exit Criteria Checklist

- [x] Modular research monorepo initialized with reproducible dependency specification (`pyproject.toml`).
- [x] Research Specification v1 ratified with falsifiable RQ1–RQ5, H1–H5, and Models A–D design.
- [x] Mathematical formulations documented across all 12 engines (`docs/research/mathematical_formulations.md`).
- [x] Dataset licensing review and non-interchangeability catalog established (`docs/research/dataset_licensing_and_registry.md`).
- [x] Programmatic scientific controls implemented and tested (chronological splitting with embargo, entity leakage detection, bootstrap CIs, calibration ECE/Brier, append-only Benchmark Ledger).
- [x] Continuous Phase 0 Governance layer operational (tamper-evident audit ledger, model registry with mandatory validation gate, policy engine).
