# ASTRAEA v1 Frozen Baseline & Audit Reconciliation

**Programme Milestone:** Phase 0 — Freeze ASTRAEA v1 & Establish Immutable Historical Baseline  
**Frozen Base Commit:** `c8d27cab96db3e18837189e778c153451fe81cd9`  
**Frozen Base Git Tree SHA:** `ae269f22bf0dc0eaa236394f47d3cd47d73ddb8d`  
**Archived v1 Artifacts:** [v1_frozen/benchmark_ledger.jsonl](../../research/benchmarks/results/v1_frozen/benchmark_ledger.jsonl) · [v1_frozen/benchmark_summary.json](../../research/benchmarks/results/v1_frozen/benchmark_summary.json) · [v1_frozen/audit_trail.jsonl](../../research/benchmarks/results/v1_frozen/audit_trail.jsonl)

> **Scientific Policy:** Historical v1 benchmark runs are never deleted or silently overwritten. They are frozen here as **exploratory v1 baselines** and formally superseded by clean-tree **ASBP-2 confirmatory runs** in ASTRAEA Research Release v2.

---

## 1. Environment, Lockfile & Dataset Content Fingerprints

| Artifact | Path | SHA-256 Digest |
| :--- | :--- | :--- |
| Dependency Lockfile | [requirements.lock](../../requirements.lock) | `c9c0ba3b30b8db5330f10b70aa7579612b090fe78036f50b65702c2f7ff81678` |
| Container Definition | [Dockerfile](../../infrastructure/deployment/Dockerfile) | `46cd5aee1f616c3758ea272d0ff2b7705ab5d1d0efb6b0d1a1cc78ed03af0b3d` |
| ULB ECC Fraud (`openml_1597`) | `data/raw/ecc_fraud/creditcard.parquet` | `d376938998183205d2b2fb13ba22956eee571750792f8eda764fb994610358c7` |
| Elliptic Bitcoin (`pyg_official`) | `data/raw/elliptic_bitcoin/raw/` | `41964716272071866c25d667604d844be95a98a7cbe822b78d481b2a77f673eb` |
| UCI Taiwan Credit (`openml_42477`) | `data/raw/taiwan_credit/taiwan_credit.parquet` | `74d3af504b8893280aa342ac409deec66b436790fdaa730d0773f38a7ff68f0c` |
| Federal Reserve FRED Panel | `data/raw/fred_macro/fred_quarterly_panel.parquet` | `b47226d6581d798a342b299ae0c331bef49989ce95d421efbf50c35b9b877636` |

---

## 2. Explicit Discrepancy & Scientific Integrity Reconciliation

### 2.1 Reconciliation A — Elliptic Post-Shift PR-AUC (`0.0523` vs. `0.0464` / `0.0409`)
- **Observed Discrepancy:** The v1 Phase 11 summary reported an Elliptic post-shift (`t=43–49`) PR-AUC of `0.0523` for `pyg_temporal_graph_net`, while the two Elliptic ledger rows (`run_7d27ccdb6792` and `run_06f4d22b5ae1`) recorded `pr_auc_post_shift = 0.0464` and `0.0409`.
- **Root Cause:** `research/experiments/real_world_phase3_elliptic.py` evaluated six models and printed all six to stdout, but logged **only** the blended `engine_02_elliptic_hybrid_tgn` (`0.50 * XGBoost + 0.50 * GNN_ensemble`) to `BenchmarkLedger`. Standalone `pyg_temporal_graph_net` achieved `0.0523` post-shift PR-AUC, whereas blending it 50/50 with `xgboost_tabular_only` (`0.0283`) pulled the logged hybrid post-shift metric down to `0.0409`. Additionally, `run_7d27ccdb6792` was executed before the GNN scaler/LayerNorm fix and `run_06f4d22b5ae1` after it, without superseding the earlier row.
- **v2 Remediation:** Under ASBP-2, every comparator model (classical, static GNN, dynamic GNN, hybrid, robust/adapted) receives its own ledger entry, prediction artifact, and explicit `run_id`.

### 2.2 Reconciliation B — Phase 9 vs. Phase 11 ECC Decision Utility (`\$3,935.67` vs. `\$3,895.67`)
- **Observed Discrepancy:** Phase 9 (`run_3eee63476db5`) reported Model D net utility of `\$3,935.67` at budget `\$2,500`, whereas Phase 11 synthesis (`run_917ab1351e9c`) recorded `model_d_ecc_net_utility_b2500 = 3895.67` (an exact `\$40.00` difference).
- **Root Cause:** In `real_world_phase9_decision_sim.py` (L129), `DecisionOptimizationEngine` was invoked with `uncertainty_penalty_lambda=25.0, urgency_weight=0.05` and real ensemble epistemic uncertainty `|p_xgb - p_gbdt|`. In `central_model_abcd_experiment.py` (L129), `DecisionOptimizationEngine` was invoked with `uncertainty_penalty_lambda=0.0` and zeroed `epistemic_uncertainty`. Without the epistemic penalty, MILP selected one additional uncertain false positive costing `\$25` investigation + `\$15` customer friction = `\$40.00` (`3935.67 - 40.00 = 3895.67`). Note also that earlier `run_efac987ae190` (`\$1,445.00`) was the pre-calibration ablation run before switching from uncalibrated HistGBDT blend to isotonic-calibrated `p_xgb`.
- **v2 Remediation:** All cross-engine and Arm A–H comparisons execute through a single ASBP-2 runner sharing identical frozen split artifacts, identical prediction artifacts, and identical optimizer hyperparameters.

### 2.3 Reconciliation C — Mixed Split Protocol & Hardcoded p-values in Phase 11
- **Observed Defect:** `central_model_abcd_experiment.py` combined stratified random borrower holdout on Taiwan Credit with chronological OOT splitting on ULB ECC under a single collapsed label (`entity_disjoint_plus_chronological_oot`), and inserted literal `0.0001` (BVAR) and `0.0050` (AFFM) p-values into `holm_bonferroni_correction()`.
- **v2 Remediation:** Every task maintains its own immutable split artifact and split semantics; Holm-Bonferroni correction in v2 reads exclusively from saved `statistical_tests/*.json` artifacts computed from paired prediction arrays using dependence-aware resampling (block/cluster/graph/Diebold-Mariano).

### 2.4 Security Carry-Forward Audit (`backend/identity/auth.py` & `backend/api/app.py`)
- **Observed Defect:** `_DEFAULT_SECRET` fell back to a hardcoded development string (`"astraea-local-hmac-secret-change-in-prod"`), and `_get_principal()` fell back to `default_local_principal(x_astraea_role)` which allowed any unauthenticated caller to escalate privileges via the `X-ASTRAEA-Role` header.
- **v2 Remediation:** Audited and remediated in Phase 6 (strict fail-closed bearer authentication by default, ephemeral cryptographically random runtime secret if unset, removal of privilege-escalating header fallback, and explicit opt-in least-privilege dev mode verified by security tests).

---

## 3. Complete v1 Ledger Audit & Missing Statistical Controls Inventory

All `17 / 17` v1 runs were executed on dirty Git working trees (`git_dirty: true`) across four intermediate commits (`3eee17c`, `e7fa9d8`, `b5f4a08`, `2f2272e`). Only `5 / 17` runs included 95% confidence intervals, and only `8 / 17` included a baseline significance p-value.

| Run ID | Engine | Dataset | Synthetic | Primary Metric | Value | 95% CI | p-value | ECE | Commit | v1 Status |
| :--- | :--- | :--- | :---: | :--- | ---: | :---: | :---: | :---: | :--- | :--- |
| `run_95bc8e0017ca` | `engine_01_fraud` | `astraea_synth_v1` | Yes | `pr_auc` | `1.0000` | Yes | Yes | Yes | `3eee17c` | `ARCHIVED_SYNTHETIC_DIRTY` |
| `run_3b1e18f56a93` | `engine_02_crime_network` | `astraea_synth_v1` | Yes | `node_pr_auc` | `1.0000` | **Missing** | **Missing** | Yes | `3eee17c` | `ARCHIVED_SYNTHETIC_DIRTY` |
| `run_9a329d1f3419` | `engine_01_fraud` | `ecc_fraud` | No | `pr_auc` | `0.7605` | Yes | Yes | Yes | `3eee17c` | `UNVERIFIED_DIRTY_SUPERSEDED_BY_V2` |
| `run_7d27ccdb6792` | `engine_02_crime_network` | `elliptic_bitcoin` | No | `node_pr_auc` | `0.7588` | Yes | Yes | Yes | `3eee17c` | `SUPERSEDED_PRE_GNN_FIX` |
| `run_06f4d22b5ae1` | `engine_02_crime_network` | `elliptic_bitcoin` | No | `node_pr_auc` | `0.7643` | Yes | Yes | Yes | `3eee17c` | `UNVERIFIED_DIRTY_SUPERSEDED_BY_V2` |
| `run_4ca1bb2cc88a` | `engine_04_econometrics` | `fred_macro` | No | `oot_rmse_drcc` | `1.4596` | **Missing** | Yes | N/A | `e7fa9d8` | `UNVERIFIED_LOSES_TO_RW_BASELINE` |
| `run_0d67416ef4b0` | `engine_05_causal` | `fred_macro` | No | `scm_ate_abs_error` | `0.0083` | **Missing** | **Missing** | N/A | `e7fa9d8` | `UNVERIFIED_MISSING_STATS` |
| `run_6c8cac831ec8` | `engine_03_credit_risk` | `taiwan_credit_default` | No | `roc_auc` | `0.7794` | Yes | Yes | Yes | `e7fa9d8` | `UNVERIFIED_DIRTY_SUPERSEDED_BY_V2` |
| `run_ab048ecba88f` | `engine_07_bayesian` | `taiwan_credit_default` | No | `ece` | `0.0140` | **Missing** | **Missing** | Yes | `e7fa9d8` | `UNVERIFIED_MISSING_STATS` |
| `run_ce91ed6e45ae` | `engine_06_adversarial` | `elliptic_bitcoin` | No | `adversarial_pr_auc` | `0.0564` | **Missing** | **Missing** | Yes | `e7fa9d8` | `UNVERIFIED_MISSING_STATS` |
| `run_4c5b3c8f7b2d` | `engine_11_affm` | `taiwan_credit_default` | No | `credit_default_auc_joint` | `0.7732` | **Missing** | **Missing** | Yes | `b5f4a08` | `UNVERIFIED_MISSING_STATS` |
| `run_d20767843a43` | `engine_08_systemic_risk` | `taiwan_credit_default` | No | `expected_loss_rel_error` | `0.0077` | **Missing** | Yes | N/A | `b5f4a08` | `UNVERIFIED_MISSING_STATS` |
| `run_efac987ae190` | `engine_09_decision` | `ecc_fraud` | No | `realized_net_utility_b2500` | `1445.00` | **Missing** | **Missing** | Yes | `2f2272e` | `SUPERSEDED_PRE_CALIBRATION` |
| `run_fb753f5a3d49` | `engine_12_simulation` | `astraea_synth_v1` | Yes | `replay_determinism` | `1.0000` | **Missing** | **Missing** | N/A | `2f2272e` | `ARCHIVED_SYNTHETIC_DIRTY` |
| `run_3eee63476db5` | `engine_09_decision` | `ecc_fraud` | No | `realized_net_utility_b2500` | `3935.67` | **Missing** | **Missing** | Yes | `2f2272e` | `UNVERIFIED_DIRTY_SUPERSEDED_BY_V2` |
| `run_0775a2432713` | `engine_12_simulation` | `astraea_synth_v1` | Yes | `replay_determinism` | `1.0000` | **Missing** | **Missing** | N/A | `2f2272e` | `ARCHIVED_SYNTHETIC_DIRTY` |
| `run_917ab1351e9c` | `engine_10_governance` | `taiwan_credit_default` | No | `model_d_vs_a_credit_auc_delta` | `0.0392` | **Missing** | Yes* | Yes | `2f2272e` | `SUPERSEDED_MIXED_SPLIT_HARDCODED_P` |

*\*Used hardcoded p-values for macro and AFFM inside Holm-Bonferroni correction; replaced in v2.*
