# ASTRAEA Phase 4–5 Real-World Benchmark Report

**Scope:** Empirical validation of Phase 4 (Engine 03 — Quantitative Credit Risk Intelligence) and Phase 5 (Engine 04 — Macroeconomic & Financial Econometrics + Engine 05 — Causal Financial Intelligence) on **real-world credit and Federal Reserve macroeconomic datasets** under ASTRAEA's scientific and governance controls.

---

## 1. Phase 4 — Engine 03 Quantitative Credit Risk Intelligence (`taiwan_credit_default`)

- **Dataset:** Real UCI/OpenML Default of Credit Card Clients (Taiwan, `openml_42477`, `is_synthetic=False`), `N = 30,000` unique borrowers with 6-month longitudinal billing, payment, and delinquency panels (`22.12%` next-month default rate).
- **Split Protocol:** Entity-disjoint stratified 60% train / 15% calibration-val / 25% holdout test (`7,500` holdout borrowers).
- **Command:** `python -m research.experiments.real_world_phase4_credit`

| Model | Holdout ROC-AUC (95% CI) | KS Statistic | Gini | Brier Score | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`credit_xgboost_calibrated`** | **0.7813** `[0.7697, 0.7936]` | **0.4258** | **0.5627** | **0.1346** | 0.0102 |
| **`engine_03_pd_ensemble`** | 0.7794 `[0.7663, 0.7921]` | 0.4189 | 0.5588 | 0.1354 | 0.0124 |
| `credit_neural_additive_model` (PyTorch NAM) | 0.7729 `[0.7589, 0.7867]` | 0.4115 | 0.5457 | 0.1366 | 0.0137 |
| `credit_probit` | 0.7462 `[0.7327, 0.7599]` | 0.3939 | 0.4923 | 0.1424 | **0.0077** |
| `credit_logistic_l2` | 0.7422 `[0.7292, 0.7559]` | 0.3979 | 0.4844 | 0.1422 | 0.0098 |

### Survival, Credit Migration, IFRS 9 ECL & Regulatory Capital Findings
1. **Statistically Significant Nonlinear Gain:** Paired bootstrap comparison of `engine_03_pd_ensemble` vs. `credit_logistic_l2` yields **`delta_AUC = +0.0372` (`p = 0.0033`, significant at 1%)**. Notably, our interpretable PyTorch **Neural Additive Model (NAM)** captures most of the nonlinear gain (`AUC = 0.7729`, `+3.07` pts over Logistic) while providing exact per-feature additive shape functions $f_j(x_j)$.
2. **Survival & Competing Risks:** On the 6-month longitudinal delinquency cohort, **PyTorch DeepSurv** achieves `C-index = 0.9750` (`TD-Brier@5m = 0.0185`) vs. **Cox PH** `C-index = 0.9693` (`TD-Brier@5m = 0.0544`), with Competing-Risks (Default vs. Full-Paydown Exit) 6-month `CIF = 0.4287`. *(Scientific caveat: because the 17 borrower features include contemporaneous 6-month payment-status summaries over the same 6-month panel, high survival concordance reflects in-panel trajectory alignment rather than prospective 12-month origination survival.)*
3. **Accounting ECL vs. Regulatory Capital Separation:** Across the `7,500` holdout borrowers (`Stage 1: 5,298`, `Stage 2: 2,064`, `Stage 3: 138`), scenario-weighted discounted **IFRS 9 ECL** equals `121,956,032.73` while **Basel III IRB Regulatory Unexpected-Loss Capital** equals `99,244,310.03`.

---

## 2. Phase 5 — Engine 04 Macro Econometrics & Engine 05 Causal Intelligence (`fred_macro` + `taiwan_credit_default`)

- **Dataset:** Real Federal Reserve FRED quarterly panel (`1991-03-31` to `2026-09-30`, `143` quarters, `is_synthetic=False`): `FEDFUNDS`, `UNRATE`, `INFLATION_YOY`, `GDP_GROWTH_YOY`, `BAA10Y`, `DRCCLACBS` (Commercial Bank Credit Card Delinquency), `DRALACBN`, `CORCCACBS`.
- **Command:** `python -m research.experiments.real_world_phase5_macro_causal`

### Engine 04 — Macroeconomic Econometrics (32-Quarter Chronological OOT Forecast: `2018–2026`)
- **Bayesian VAR (Minnesota Prior) vs. Frequentist VAR:** On out-of-time US commercial bank credit card delinquency (`DRCCLACBS`), **BVAR (`RMSE = 1.4596`, `CRPS = 0.9180`) beat Frequentist VAR (`RMSE = 1.7527`) by 16.7% with Diebold-Mariano `p < 0.0001`**.
- **Structural Break Honesty (COVID Forbearance Anomaly):** A naive Random Walk achieved `RMSE = 0.5211` over 2018–2026, and Jordà Local Projections (`UNRATE -> DRCCLACBS`) estimated `beta = -0.1721` (`SE = 0.0308`) at `h = 6Q` because the 2020 COVID-19 unemployment spike (`14.7%`) coincided with unprecedented fiscal stimulus & loan forbearance that temporarily *depressed* US credit card delinquencies.
- **Regimes, Volatility & Cointegration:** Markov-Switching cleanly separated low-delinquency (`1.56%` mean) vs. high-stress (`3.72%` mean) regimes (`current_stress_prob = 1.000` in 2026); `GARCH(1,1)` persistence = `0.999`; Engle-Granger cointegration (`UNRATE`, `DRCCLACBS`) `p = 0.0558`.
- **Macroeconomic Credit Stress Propagation (`+200 bps` rate hike + `+2.5%` unemployment):** Propagated into the real 30k Taiwan portfolio via Vasicek PIT/TTC factor shift + downturn LGD add-on -> Portfolio PD `22.12% -> 48.19%` (**`2.37x` ECL uplift**).

### Engine 05 — Causal Financial Intelligence
- **Ground-Truth SCM Recovery:** On `build_credit_deterioration_scm()`, 5-fold Cross-Fitted Double ML recovered `borrower_leverage -> credit_distress` ATE = **`0.4743`** vs. true interventional ATE **`0.4660`** (**absolute error = `0.0083`**).
- **Real FRED Macroeconomic DML (`UNRATE -> DRCCLACBS`, controlling for lagged delinquency, Fed Funds, inflation, GDP, Baa spreads):** `theta = +0.0349` (`95% CI [-0.0344, +0.1042]`, `p = 0.3233`, Cinelli-Hazlett `RV = 0.081`, placebo refutation passed) — honestly reflecting weak contemporaneous identification across the 2020 forbearance break.
- **Real 30,000-Borrower Taiwan Attribution (5-Fold Cross-Fitted DML):** Decomposed next-month default into delinquency buildup (`max_dpd_6m`: **`81.64%` share**) vs. current utilization (`utilization_latest`: **`18.36%` share**).
- **PC Causal Discovery (Fisher-$z$, $\alpha=0.01$) on Real FRED Data:** Recovered the textbook macro-financial skeleton directly from 35.5 years of data:
  - `FEDFUNDS -- UNRATE`
  - `FEDFUNDS -- BAA10Y`
  - `FEDFUNDS -- DRCCLACBS`
  - `UNRATE -- DRCCLACBS`
  - `INFLATION_YOY -- BAA10Y`
