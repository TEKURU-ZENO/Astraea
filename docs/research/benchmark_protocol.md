# ASTRAEA Benchmark & Scientific Validation Protocol

**Document:** Phase 0 Experimental & Evaluation Standards  
**Enforcement:** Programmatically checked via `research/benchmarks/` and gated by `governance/policy/`.

---

## 1. Non-Negotiable Scientific Controls

Every experiment logged to the ASTRAEA Benchmark Ledger MUST satisfy all eight mandatory controls:

1. **Chronological Splitting (No Random Shuffles for Temporal Data):**  
   $$\max_{i \in \text{Train}} t_i + \Delta_{\text{embargo}} \le \min_{j \in \text{Val}} t_j, \qquad \max_{j \in \text{Val}} t_j + \Delta_{\text{embargo}} \le \min_{k \in \text{Test}} t_k$$
   where $\Delta_{\text{embargo}} \ge 0$ accommodates label maturation lag (e.g., chargeback reporting delay in fraud, 90-DPD default observation window in credit).
2. **Entity-Level Leakage Prevention:**  
   When evaluating generalization to unseen entities (new customers, new borrowers, unseen fraud rings), entity sets MUST be strictly disjoint: $\mathcal{E}_{\text{Train}} \cap \mathcal{E}_{\text{Test}} = \emptyset$. When evaluating longitudinal behavior on persistent accounts, strict point-in-time feature cutoffs ($\mathcal{F}_t$) must be verified with zero future-edge or future-aggregate leakage.
3. **Out-of-Time (OOT) Testing:** Every model promoted past `EXPERIMENTAL` must report performance on an untouched future OOT holdout window.
4. **No Accuracy Vanity Metrics:** Raw classification accuracy is prohibited as a primary metric on imbalanced fraud or credit default tasks.
5. **Strong Domain Baselines:** Every proposed model must be benchmarked against well-tuned established baselines under identical splits, features, and compute accounting.
6. **Uncertainty & Statistical Significance:** Point metrics MUST be accompanied by 95% confidence intervals (paired bootstrap or analytic) and paired hypothesis test p-values (paired bootstrap/permutation, DeLong for ROC-AUC, Diebold-Mariano for time-series forecasts) with Holm-Bonferroni correction across multiple comparisons.
7. **Calibration Assessment:** Probabilistic predictors MUST report Expected Calibration Error (ECE) and Brier Score (with reliability/resolution decomposition) alongside discrimination metrics.
8. **Deterministic Reproducibility:** Every run captures Git commit SHA, dirty-tree flag, canonical config SHA-256 hash, dataset version hash, random seed, and Python/hardware environment snapshot.

---

## 2. Engine-by-Engine Evaluation Matrix & Required Baselines

| Engine | Primary Metrics | Secondary / Diagnostic Metrics | Mandatory Strong Baselines |
| :--- | :--- | :--- | :--- |
| **01 — Fraud** | PR-AUC, Recall@K, Expected False-Positive Cost | ROC-AUC, Precision@K, ECE, Brier, Alert Latency | Tuned LightGBM, XGBoost, Logistic Regression (L2), Isolation Forest (unsupervised) |
| **02 — Crime Networks** | Network / Ring Recall, Detection Lead Time | Node PR-AUC, Subgraph Precision@K, Community NMI/ARI | Tabular GBDT + hand-crafted graph degree features, Static GraphSAGE, Louvain + rules |
| **03 — Credit Risk** | ROC-AUC, KS Statistic, Brier Score, Horizon Calibration (ECE) | Gini Stability Slope (OOT), LGD/EAD MAE & RMSE, Survival C-index, Time-dependent Brier | Penalized Logistic Regression (WoE), Cox PH, LightGBM + isotonic/Platt calibration |
| **04 — Econometrics** | Out-of-sample RMSE / MAE, CRPS (density forecast) | Regime classification F1, Diebold-Mariano test vs. random walk / AR(p) | AR(p), Random Walk, Frequentist VAR, GARCH(1,1) |
| **05 — Causal AI** | Counterfactual PEHE / RMSE (synthetic ground truth), Identification Refutation Pass Rate | Confounding sensitivity bounds ($\Gamma$), Overlap/Positivity coverage | Naive observational regression, Propensity-score IPW, OLS with controls |
| **06 — Adversarial AI** | Adversarial PR-AUC under attack, Drift Recovery Time (steps) | OOD AUROC, Worst-group accuracy / PR-AUC | Standard ERM model without DRO/retraining, Periodic full retraining |
| **07 — Bayesian AI** | ECE, Brier Score, Conformal Coverage Gap ($|\text{cov} - (1-\alpha)|$) | Risk-Coverage AUC (AURC), Epistemic OOD AUROC | Single deterministic MLP/GBDT + Platt/Temperature scaling |
| **08 — Portfolio & Systemic** | Expected Loss Calibration, Tail-Risk Backtest (Kupiec / Christoffersen / ES exceedance) | Contagion loss rank correlation, Concentration HHI sensitivity | Independent binomial default model, Gaussian single-factor Vasicek model |
| **09 — Decision Optimization** | Expected Utility $\mathbb{E}[U(\pi)]$ under budget $B$, Investigation Yield | False-positive customer friction rate, Regret over time | Static threshold ranking, Greedy score-only top-$K$ selection |
| **10 — Governance & XAI** | Faithfulness (deletion/insertion AUC), Group Calibration Gap, Equalized Odds Diff | Audit chain integrity (100% pass), Counterfactual validity & sparsity | Permutation importance, Global feature importance |
| **11 — AFFM** | Cross-task Transfer Gain ($\Delta$ vs. Model A), Low-label sample efficiency | Negative Transfer Matrix $\Delta_{a \leftarrow b}$, OOT calibration under shift | Model A (isolated best GBDT + standalone GNN + standalone survival model) |
| **12 — Simulation Lab** | Ground-Truth Parameter Recovery, Stylized-Fact Consistency | Counterfactual replay determinism (100% seed reproducibility) | Static historical replay, Independent Monte Carlo draws |

---

## 3. Central Unified vs. Isolated Experiment Protocol

To test **RQ2** and the flagship thesis (Section 4 of Research Specification v1):

1. Fix a shared multi-task benchmark environment (first on `astraea_synth_v1` with coupled fraud + entity graph + credit + macro ground truth, then cross-validated on public real datasets with domain-specific protocols).
2. Evaluate **Model A** (isolated), **Model B** (shared representation), **Model C** (shared temporal graph + uncertainty), and **Model D** (full ASTRAEA with causal + decision layer).
3. Run across at least 5 independent random seeds and multiple rolling OOT time windows.
4. Report a mandatory **Negative Transfer Audit Table** showing whether joint training degrades any individual task relative to Model A. Any degradation exceeding 1 standard error must be explicitly reported and analyzed—never hidden behind aggregate averages.

---

## 4. Benchmark Ledger Schema

Every official benchmark result is appended to `.astraea/ledger/benchmark_ledger.sqlite` (mirrored to append-only JSONL) with:
- `run_id`, `timestamp_utc`, `engine`, `experiment_arm` (`A`/`B`/`C`/`D`/custom)
- `dataset_id`, `dataset_version`, `is_synthetic`
- `split_protocol` (`chronological_oot`, `embargo_seconds`, `entity_disjoint`)
- `leakage_check_passed` (boolean attestation from `research.benchmarks.splits`)
- `metrics` (point estimates + 95% CI bounds + p-value vs. baseline)
- `reproducibility` (`git_commit`, `git_dirty`, `config_hash`, `seed`, `python_version`)
