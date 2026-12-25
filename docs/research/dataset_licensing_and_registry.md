# ASTRAEA Dataset Licensing Review & Public Benchmark Registry

**Document:** Phase 0 Dataset Specification  
**Purpose:** Establish strict provenance, licensing compliance, privacy classification, and non-interchangeability protocols before any model training begins.

---

## 1. Fundamental Data Discipline Rules

1. **Datasets Are Not Interchangeable:** Synthetic, anonymized, real-world retail, crypto-graph, and macroeconomic datasets have radically different label semantics, class balances, sampling biases, and temporal dynamics. ASTRAEA **never** pools metrics across heterogeneous datasets or claims cross-domain equivalence without an explicit cross-dataset transfer protocol.
2. **Raw Data Exclusion:** Raw downloaded datasets MUST stay outside Git (`data/raw/`, ignored in `.gitignore`), tracked exclusively via deterministic hashes, metadata manifests, and DVC/registry pointers.
3. **License Verification Gate:** No dataset may be ingested into the benchmark ledger unless its redistribution, commercial/research restriction, and privacy terms are recorded in `research/datasets/catalog.py`.

---

## 2. Initial Public Benchmark Datasets

| Dataset ID | Primary Engine(s) | Domain / Modality | Nature | Licensing / Terms Review | Known Limitations & Required Controls |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ecc_fraud` | Engine 01 (Fraud) | European Credit Card Transactions (2 days, 284,807 txns, 0.172% fraud) | Real, PCA-anonymized (`V1..V28`) | Open / DbCL v1.0 (ULB Machine Learning Group via Kaggle) — research/academic permitted with attribution | Extreme class imbalance; only 48 hours (no seasonal drift); PCA features prevent semantic explainability & entity graphs. **Use for fast tabular baseline & calibration sanity checks only.** |
| `ieee_cis_fraud` | Engines 01, 02, 07 | Payment Fraud (transactions + identity/device tables) | Real, anonymized e-commerce | Kaggle Competition Rules — verify non-commercial research use only; no redistribution of raw data | Contains temporal ordering (`TransactionDT`) and partial entity proxies (cards, emails, devices). High missingness; card-level entity leakage risk if split randomly. **Enforce strict chronological + card/entity-disjoint splits.** |
| `home_credit_default` | Engine 03 (Credit), Engine 07 | Consumer Credit Default Risk (application + bureau + installments + POS) | Real, anonymized | Kaggle Competition Rules — research use only; no redistribution | Rich relational multi-table history, but lacks explicit macro calendar dates in main table; static snapshot labels (cannot directly estimate PIT macro sensitivity alone). |
| `home_credit_stability` | Engines 03, 06, 07 | Credit Risk Model Stability over time | Real, anonymized temporal panel | Kaggle Competition Rules — research use only; no redistribution | Specifically designed to test temporal stability (Gini slope & residual std over `WEEK_NUM`). Ideal for out-of-time drift, calibration stability, and distribution-shift benchmarks. |
| `dgraph_fin` | Engines 02, 01, 11 | Large-scale Dynamic Financial Graph (3.7M nodes, 4.3M dynamic edges) | Real, anonymized micro-finance social/emergency-contact graph | Academic Research License (registration required via DGraph website; non-commercial research only) | High proportion of background/unlabeled nodes (~67%); strong temporal edge structure. **Primary benchmark for Engine 02 heterogeneous/temporal GNNs and semi-supervised discovery.** |
| `paysim` | Engines 01, 02, 06, 12 | Mobile Money Transactions (~6.3M txns, 743 hourly steps) | Synthetic (calibrated from real mobile money logs) | CC BY-SA 4.0 (Kaggle / E.A. Lopez-Rojas) — open research & redistribution with attribution | Fraud logic follows stylized synthetic rules (transfer -> cash-out); trivial features can leak label (`oldbalanceOrg` / `newbalanceOrig` artifacts). **Never cite PaySim accuracy alone as real-world fraud proof; use for streaming pipeline & graph-flow prototyping.** |
| `elliptic_bitcoin` | Engines 02, 06 | Bitcoin Transaction Graph (203k nodes, 234k directed edges, 49 timesteps) | Real blockchain subgraph with labeled illicit/licit clusters | Open research dataset (Elliptic / MIT-IBM Watson AI Lab; check Kaggle/Elliptic terms — attribution required) | Contains sharp structural/temporal shift around timestep 43 (dark-market shutdown); ~77% unknown labels. **Excellent benchmark for temporal graph drift & OOD detection (Engine 06).** |
| `fred_macro` | Engines 04, 05, 08 | Macroeconomic & Financial Time Series (rates, CPI, GDP, unemployment, spreads, VIX) | Public official time series | Public domain / Federal Reserve Bank of St. Louis terms (verify third-party proprietary series like ICE BofA/S&P before redistributing) | Vintage revision effects (real-time vs. revised GDP/unemployment). **Use ALFRED / vintage-aware alignment where possible to avoid lookahead bias.** |

---

## 3. Additional Institutional & Regulatory Macro Sources

| Source ID | Scope | Usage in ASTRAEA | Access & Compliance Notes |
| :--- | :--- | :--- | :--- |
| `bis_stats` | Global credit-to-GDP gaps, banking exposures, debt service ratios | Engine 04 & Engine 08 systemic indicators | Open BIS statistical terms with attribution |
| `world_bank_open` | Cross-country macroeconomic & financial development indicators | Engine 04 multi-country context | CC BY 4.0 (World Bank Open Data) |
| `cfpb_public` | Public consumer complaint & HMDA mortgage public lending datasets | Engine 03 fairness / lending transparency benchmarks | Public domain (US federal open data) |
| `rbi_public` | India banking statistics, repo/policy rates, NPA ratios, sectoral credit deployment | Engine 04 & India-facing regulatory alignment (RBI / DPDP) | Public RBI Database on Indian Economy (DBIE) terms with attribution |

---

## 4. Synthetic Ground-Truth Benchmarks (Phase 1 & Engine 12)

Because public financial datasets rarely contain simultaneous ground truth for **transactions + entity graphs + credit repayments + macroeconomic shocks + causal counterfactuals**, ASTRAEA will construct a versioned, deterministic **ASTRAEA Synthetic Financial Benchmark (`astraea_synth_v1`)** in Phase 1 (expanded into the full Agent-Based Digital Twin in Phase 9).

Every synthetic dataset release must:
- Record exact generator version, PRNG seed, and structural causal parameters.
- Be clearly tagged `is_synthetic = True` in the Benchmark Ledger so synthetic results are **never** conflated with real-world empirical findings.
