# ASTRAEA Phase 1–3 Real-World Benchmark Report

**Scope:** Empirical validation of Phase 1 (Data Plane), Phase 2 (Engine 01 — Financial Fraud Intelligence), and Phase 3 (Engine 02 — Financial Crime Network Intelligence) on **real-world financial datasets** under strict chronological out-of-time (OOT) anti-leakage controls.

---

## 1. Phase 2 — Engine 01 Financial Fraud Intelligence (`ecc_fraud`)

- **Dataset:** Real ULB European Credit Card Fraud (`openml_1597`, `is_synthetic=False`), `N = 284,807` transactions.
- **Split Protocol:** Strict chronological split (60% train / 15% validation / 25% OOT test) with **1,800s (30-minute) embargo gap** (`leakage_check_passed=True`).
- **OOT Test Set:** `68,236` transactions containing `89` confirmed frauds (`0.130%` base rate).
- **Command:** `python -m research.experiments.real_world_phase2_ecc`

| Model | OOT PR-AUC (95% CI) | OOT ROC-AUC | Recall@100 | Cost Savings | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`engine_01_ensemble`** | **0.7605** `[0.6695, 0.8504]` | 0.9716 | 0.753 | **+57.1%** | 0.0133 |
| `xgboost_calibrated` | 0.7393 `[0.6463, 0.8247]` | **0.9832** | **0.764** | +57.0% | **0.0001** |
| `hist_gbdt` | 0.7477 `[0.6525, 0.8381]` | 0.9699 | 0.742 | +52.6% | 0.0379 |
| `logistic_l2_balanced` | 0.7492 `[0.6540, 0.8518]` | 0.9777 | 0.742 | -57.9% | 0.0871 |
| `vae_zeroday` (unsupervised) | 0.0508 `[0.0381, 0.0684]` | 0.9473 | 0.034 | -33.9% | 0.0570 |
| `isolation_zeroday` (unsupervised) | 0.0372 `[0.0276, 0.0505]` | 0.9490 | 0.079 | -115.2% | 0.2415 |

### Scientific Takeaways (Phase 2)
1. **Why calibration & cost-sensitive metrics are mandatory:** `logistic_l2_balanced` achieves competitive ranking (`0.7492 PR-AUC`), yet **loses money (`-57.9%`)** at the cost-optimal operating point due to class-reweighting miscalibration (`ECE = 0.0871`). Calibrated XGBoost (`ECE = 0.0001`) and Engine 01 Ensemble (`ECE = 0.0133`) convert comparable ranking into **`+57.1%` net financial loss reduction**.
2. **Zero-day unsupervised discovery:** Trained solely on benign transactions (`Class=0`), `vae_zeroday` and `isolation_zeroday` reach `0.947–0.949 ROC-AUC` and **~30–40x lift over the `0.0013` base rate** without seeing a single fraud label.
3. **Statistical honesty:** Paired bootstrap comparison of `engine_01_ensemble` vs `logistic_l2_balanced` on PR-AUC alone yields `delta = +0.0113` (`p = 0.7575`, not significant on 89 OOT frauds alone); the decisive advantage lies in calibration and asymmetric dollar savings.

---

## 2. Phase 3 — Engine 02 Crime Network Intelligence (`elliptic_bitcoin`)

- **Dataset:** Real Elliptic Bitcoin Transaction Network (`pyg_official`, `is_synthetic=False`), `203,769` real Bitcoin transactions, `234,355` directed payment edges, `165` features across `49` chronological timesteps (`4,545` illicit, `42,019` licit).
- **Split Protocol:** Strict causal temporal graph split: Train timesteps `1–30`, Validation `31–34`, OOT Test `35–49` (`16,670` labeled OOT nodes, `1,083` illicit). Training snapshot zeroes all node features and removes all edges with `time_step > 34` (zero future leakage), and feature scalers fit strictly on `train_mask`.
- **Command:** `python -m research.experiments.real_world_phase3_elliptic`

| Model | OOT PR-AUC (95% CI) | OOT ROC-AUC | Pre-Shift (`t=35–42`) | Post-Shift (`t=43–49`) | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`engine_02_hybrid_graph_xgb`** | **0.7643** `[0.7431, 0.7884]` | **0.9214** | 0.8916 | 0.0409 | 0.0287 |
| `xgboost_tabular_only` | 0.7596 `[0.7352, 0.7851]` | 0.8813 | **0.8939** | 0.0283 | **0.0243** |
| `pyg_graphsage` | 0.4357 `[0.4048, 0.4675]` | 0.8700 | 0.5194 | 0.0470 | 0.0563 |
| `engine_02_gnn_ensemble` | 0.4287 `[0.3981, 0.4597]` | 0.8760 | 0.5131 | 0.0418 | 0.0372 |
| `pyg_temporal_graph_net` | 0.3978 `[0.3656, 0.4260]` | 0.8704 | 0.4777 | **0.0523** | 0.0418 |
| `pyg_gatv2` | 0.3516 `[0.3233, 0.3783]` | 0.8547 | 0.4408 | 0.0379 | 0.0491 |

### Scientific Takeaways (Phase 3)
1. **Distribution-shift resilience (Dark-Market Shutdown at `t=43`):** Pure tabular XGBoost collapses from `0.8939` pre-shift to `0.0283` post-shift. Our PyTorch Geometric **`TemporalGraphNetwork`** achieves the strongest post-shift PR-AUC (**`0.0523`**, **`+85%` relative improvement** over Tabular XGBoost) by leveraging temporal neighborhood topology.
2. **Hybrid Graph + Tabular Synthesis (`engine_02_hybrid_graph_xgb`):** Combining PyG temporal graph representations with calibrated tabular XGBoost preserves top pre-shift precision while improving overall OOT ROC-AUC by **`+4.01` points (`0.8813 -> 0.9214`)**, lifting OOT PR-AUC to **`0.7643`**, and boosting post-shift PR-AUC by **`+44.5%` (`0.0283 -> 0.0409`)**.
3. **Why synthetic data is reserved for unit tests only:** On `astraea_synth_v1`, even simple Logistic Regression hit `1.0000 PR-AUC`. Real-world benchmarks immediately exposed realistic calibration failures, class-imbalance precision limits, and the `t=43` concept-drift cliff that motivates Phase 6 (Adversarial & Bayesian Intelligence).
