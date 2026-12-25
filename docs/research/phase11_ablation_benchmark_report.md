# Phase 11 Scientific Validation & Flagship Ablation Benchmark Report

**Milestone:** `ASTRAEA Research Release v1` (Phase 11 — Independent Ablations, Multiple-Testing Correction & Governance Verification)  
**Script:** `python -m research.ablations.central_model_abcd_experiment`  
**Machine-Readable Results:** [benchmark_ledger.jsonl](../../research/benchmarks/results/benchmark_ledger.jsonl) | [benchmark_summary.json](../../research/benchmarks/results/benchmark_summary.json)  
**Ledger Run ID:** `run_917ab1351e9c` (`17` total recorded runs across Engines 01–12)

---

## 1. Central Experiment: Unified vs. Isolated Financial Intelligence (Models A–D)

| Experimental Arm | Core Architecture | Measured Real-World Out-of-Time / Holdout Performance |
| :--- | :--- | :--- |
| **Model A — Isolated Baselines** | Logistic / Tabular GBDT + Frequentist VAR + Independent Portfolio + Greedy Score-Only Top-K | ECC Fraud Logistic loses `-57.9%` cost (`ECE=0.0871`); Taiwan Credit Logistic `AUC=0.7422`; Elliptic Tabular XGB drops to `0.0283` PR-AUC post-shift (`t=43–49`); ECC Score-Only Net Utility = `\$2,472.97` (`B=\$2,500`) and `-\$1,019.45` (`B=\$5,000`). |
| **Model B — Shared Representation (AFFM)** | Multimodal Temporal Transformer + Tabular + Document + PyG Graph SSL + PCGrad Heads | Scarce-label transfer (`5%` Taiwan labels, `n=1,125`): SSL AFFM `AUC=0.6998` vs. Scratch `0.6861` (`+0.0138`, **Holm-Bonferroni `p=0.0066`**). Full-graph SSL AFFM reaches `0.8841` OOT ROC-AUC on Elliptic 203k. Negative-transfer audit flags `-0.0133` MAE on auxiliary utilization regression while protecting Credit Default (`+0.0003`). |
| **Model C — Temporal Graph + Uncertainty + DRO** | PyG `GraphSAGE`/`GATv2`/`TGN` + Deep Ensemble/BNN/Conformal/ACI + CVaR & Group DRO | Elliptic Hybrid Graph+XGB lifts OOT ROC-AUC `0.8813 -> 0.9214` (`+4.01` pts); `TGN` lifts post-shift PR-AUC `+85%` (`0.0283 -> 0.0523`); CVaR+Group DRO beats ERM by `+24.07` OOT PR-AUC (`0.6761` vs `0.4354`). Taiwan Selective Conformal achieves `89.60%` coverage (target `90%`) and `26.2%` error rate reduction at `80%` coverage. |
| **Model D — Full ASTRAEA** | Model C + Causal DML/SCM + HiGHS MILP Decision Utility + Student-$t$ Copula/EVT/Contagion + Engine 10 XAI/Fairness | ECC Real Decision Utility (`B=\$2,500`): `\$3,935.67` vs. Score-Only `\$2,472.97` (`+\$1,462.70`, `7.58x` yield; `+\$4,955.12` at `B=\$5,000`). FRED 32Q OOT `DRCCLACBS` Forecast: Minnesota BVAR (`RMSE=1.4596`) beats VAR (`1.7527`, **Holm `p=0.0003`**). Taiwan 7.5k Portfolio Student-$t$ EL calibrated within `0.77%` of realized holdout loss; FRED `CORCCACBS` 119Q tail backtest passes Kupiec (`p=0.3606`, ES Ratio `1.007`). |

---

## 2. Holm-Bonferroni Multiple-Testing Correction

Paired bootstrap and Diebold-Mariano significance tests across primary research hypotheses, adjusted jointly via Holm-Bonferroni step-down correction ($\alpha = 0.05$):

| Hypothesis Test | Dataset | Raw Two-Sided $p$-value | Holm-Bonferroni Adjusted $p$-value | Significant ($\alpha=0.05$) |
| :--- | :--- | ---: | ---: | :---: |
| `H3_macro_bvar_vs_var_dm` (BVAR vs. VAR OOT Forecast) | Real FRED (1991–2026) | `0.00010` | **`0.00030`** | PASS |
| `H3_credit_ensemble_vs_logistic` (Calibrated Credit vs. Logistic) | Real Taiwan Credit (30k) | `0.00332` | **`0.00664`** | PASS |
| `H2_affm_5pct_ssl_vs_scratch` (AFFM 5% Label SSL Transfer) | Real Taiwan Credit (30k) | `0.00500` | **`0.00664`** | PASS |

---

## 3. Engine 10 Governance Verification (Fairness & XAI on Real Taiwan Credit 30k)

| Governance Audit | Metric | Measured Result | Threshold / Standard | Status |
| :--- | :--- | ---: | :--- | :---: |
| **Demographic Fairness (Gender)** | Disparate Impact Ratio (4/5ths rule) | **`0.9832`** | $\ge 0.80$ | **PASS** |
| **Demographic Fairness (Gender)** | Equalized Odds Difference ($\max(\Delta\text{TPR}, \Delta\text{FPR})$) | **`0.0331`** | $\le 0.10$ | **PASS** |
| **Calibration Equity (Gender)** | Max Subgroup Calibration Gap | **`0.0108`** | $\le 0.05$ | **PASS** |
| **Model Calibration (Holdout)** | Expected Calibration Error (ECE) / Brier | **`0.0102` / `0.1346`** | Well-calibrated | **PASS** |
| **Shapley Feature Attribution** | Efficiency Axiom Gap ($|\sum \phi_i - (f(x) - E[f])|$) | **`0.00672`** | $\approx 0$ (Monte Carlo) | **PASS** |
| **Constrained Counterfactual XAI** | Actionable recourse respecting immutable features (`age`, `education`, `marriage`) | Verified (`found=True`) | Immutable set unchanged | **PASS** |

---

## 4. Scientific Controls & Reproducibility Summary

- **Leakage Checks:** `17 / 17` ledger runs passed programmatic chronological / entity-disjoint anti-leakage assertions (`leakage_check_passed=true`).
- **Audit Ledger Integrity:** `30 / 30` cryptographic SHA-256 hash-chained governance events verified intact (`python -m astraea audit-verify`).
- **Automated Test Suite:** `40 / 40` unit, scientific, robustness, and FastAPI/orchestrator integration tests passing (`python -m pytest -v`).
